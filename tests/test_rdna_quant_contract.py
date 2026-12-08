"""Check the RDNA host implementation against the wire codecs and recorded groups."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace

import pytest

from _nvfp4_nan_probes import VLLM_SM121_NAN_PROBES, bf16_hex_to_fp16_bits
from _rdna_quant_build import host_primitives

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


def test_host_primitives_match_vllm_sm121_nan_probes(host_primitives):
    inputs = "\n".join(" ".join([v["global_scale"], *v["input"]]) for v in VLLM_SM121_NAN_PROBES)
    run = subprocess.run([str(host_primitives), "--dump"], input=inputs, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    rows = [list(map(int, line.split())) for line in run.stdout.splitlines()]
    assert len(rows) == 256 + len(VLLM_SM121_NAN_PROBES)
    for vector, result in zip(VLLM_SM121_NAN_PROBES, rows[256:]):
        assert result == [vector["stored_scale"], *vector["codes"]], vector["id"]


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
    from tessera.serving import ext

    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    build_dir = tmp_path / f"build{ext.GUARDED_BUILD_SUFFIX}"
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
        for v in VLLM_SM121_NAN_PROBES:
            g = struct.unpack(">f", bytes.fromhex(v["global_scale"][2:]))[0]
            nibbles = v["codes"]
            want_q = [[lo | hi << 4 for lo, hi in zip(nibbles[::2], nibbles[1::2])]]
            for dtype, raw in (
                (torch.bfloat16, [int(s, 16) for s in v["input"]]),
                (torch.float16, [bf16_hex_to_fp16_bits(s) for s in v["input"]]),
            ):
                x = torch.tensor(raw, dtype=torch.uint16).view(dtype)
                q, s = e2m1_group16_ue4m3_static(x.reshape(1, 16).cuda(), g)
                assert s.tolist() == [[v["stored_scale"]]], (v["id"], dtype)
                assert q.tolist() == want_q, (v["id"], dtype)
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
        non_nan = groups.abs().masked_fill(groups.isnan(), -1.0).amax(-1)
        all_nan = groups.isnan().all(-1)
        level = (non_nan.double() / 6).float().mul(g).clamp(0, 448)
        sb_u8 = torch.where(
            all_nan,
            torch.tensor(0x7F, dtype=torch.uint8),
            level.to(torch.float8_e4m3fn).view(torch.uint8),
        )
        step = (sb_u8.view(torch.float8_e4m3fn).float().double() / g).float().unsqueeze(-1)
        magnitude = (groups.double() / step.double()).float().abs()
        midpoints = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)
        n = sum((magnitude.ge(mid) if i % 2 else magnitude.gt(mid)).byte() for i, mid in enumerate(midpoints))
        n = torch.where(step == 0, 0, n) | (groups.signbit().byte() << 3)
        n = torch.where(groups.isnan() | all_nan.unsqueeze(-1), torch.tensor(7, dtype=torch.uint8), n)
        want = (n[..., ::2] | (n[..., 1::2] << 4)).reshape(a.shape[0], -1)
        for source in (x, scalar):
            packed, scales = e2m1_group16_ue4m3_static(source, g)
            record(packed)
            record(scales)
            assert torch.equal(sb_u8, scales.cpu())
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


def test_quantizers_refuse_hip_work_item_grid_overflow():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    from tessera import rdna_quant

    if rdna_quant.probed_platform_token(torch.cuda.current_device(), torch) not in rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    max_grid_x = (2**32 - 1) // 256
    over = torch.zeros((max_grid_x + 1, 1), device="cuda", dtype=torch.bfloat16)
    over[0, 0] = 1.5
    over[max_grid_x - 1, 0] = 1.5
    at_limit = over[:max_grid_x]
    q, s = rdna_quant.fp8_per_token_dynamic(at_limit)
    torch.cuda.synchronize()
    assert q.shape == (max_grid_x, 1) and s.shape == (max_grid_x, 1)
    assert q[-1, 0].view(torch.uint8).item() == q[0, 0].view(torch.uint8).item() != 0
    assert s[-1, 0].item() == s[0, 0].item() > 0
    codes, scales = rdna_quant.e4m3_per_row_unfloored_t2_packed(at_limit, pad_zero_row=False)
    torch.cuda.synchronize()
    assert codes.shape == (2, max_grid_x, 1) and scales.shape == (2, max_grid_x)
    assert torch.equal(codes[:, -1].view(torch.uint8), codes[:, 0].view(torch.uint8))
    assert codes[0, -1, 0].view(torch.uint8).item() != 0
    assert torch.equal(scales[:, -1], scales[:, 0])
    del q, s, codes, scales
    with pytest.raises(RuntimeError, match="grid limit"):
        rdna_quant.fp8_per_token_dynamic(over)
    ext = rdna_quant._extension(over)
    with pytest.raises(RuntimeError, match="grid limit"):
        ext.e4m3_per_row_unfloored_t2_packed(at_limit, True)
    over16 = torch.zeros((max_grid_x + 1, 16), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="grid limit"):
        rdna_quant.e2m1_group16_ue4m3_static(over16, 1.)
