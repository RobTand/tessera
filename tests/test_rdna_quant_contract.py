"""Check the RDNA host implementation against the wire codecs and recorded groups."""
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from types import SimpleNamespace

import pytest

from tessera.alphabet import E2M1_VALUES
from tessera.fp8 import E4M3FN_NAN_BYTES, e4m3fn_decode

ROOT = Path(__file__).resolve().parents[1]


def test_host_primitives_match_codebooks_and_published_groups(tmp_path):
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

    contract = json.loads((ROOT / "src/tessera/serving/runtime_contract.json").read_text())
    records = contract["activation_quantizers"]["platforms"]["sm_121"]
    vectors = [v for record in records
               for v in record["contracts"]["e2m1_group16_ue4m3_static"]["vectors"]]
    inputs = "\n".join(" ".join([v["global_scale"], *v["input"]]) for v in vectors)
    run = subprocess.run([str(executable), "--dump"], input=inputs, capture_output=True, text=True)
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
    assert Path(calls[0]["sources"][0]).parent == build_dir
    for name in ("rdna_quant.cu", "rdna_quant.cuh", "rdna_wmma.cuh"):
        assert (build_dir / name).is_file()


def _local_include_closure(csrc: Path, entry: str) -> set[str]:
    import re
    seen: set[str] = set()
    stack = [entry]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        text = (csrc / name).read_text()
        for inc in re.findall(r'^\s*#include\s+"([^"]+)"', text, flags=re.MULTILINE):
            if (csrc / inc).is_file():
                stack.append(inc)
    return seen


def _rdna_regdirect_lane_names():
    names = sorted(p.stem for p in (ROOT / "src" / "tessera").glob("rdna_regdirect*.py"))
    assert names, "expected at least one tessera.rdna_regdirect* module"
    return names


@pytest.mark.parametrize("module_name", _rdna_regdirect_lane_names())
def test_rdna_regdirect_stages_and_hashes_transitive_includes(monkeypatch, tmp_path, module_name):
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension
    # Static imports keep all RDNA lane modules in hermetic Bazel runfiles; the actual
    # parametrize list is discovered from src/tessera/rdna_regdirect*.py above (Rule 3).
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16

    _ = (rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16)
    pkg_dir = Path(rdna_quant.__file__).resolve().parent
    csrc = pkg_dir / "serving" / "csrc"

    shadow_pkg = tmp_path / "shadow_pkg"
    shadow_csrc = shadow_pkg / "serving" / "csrc"
    shutil.copytree(csrc, shadow_csrc)
    for p in shadow_csrc.iterdir():
        if p.is_file():
            p.chmod(0o644)
    monkeypatch.setattr(rdna_quant, "__file__", str(shadow_pkg / "rdna_quant.py"))
    monkeypatch.setattr(rdna_quant, "ensure_toolchain_on_path", lambda *_: None)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1151")
    monkeypatch.setattr(cpp_extension, "load", lambda **settings: settings)

    mod = importlib.import_module(f"tessera.{module_name}")
    build = tmp_path / f"{module_name}{rdna_quant.GUARDED_BUILD_SUFFIX}"
    build.mkdir()
    pinned = []
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *a, **k: str(build))
    monkeypatch.setattr(rdna_quant, "pin_build_arch", lambda arch, _: pinned.append(arch))
    rdna_quant._load.cache_clear()
    try:
        call = mod._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))
        assert pinned == ["gfx1151"]
        assert call.get("keep_intermediates", True) is not False
        assert len(call["sources"]) == 1
        entry = Path(call["sources"][0]).name
        assert call["sources"] == [str(build / entry)]
        assert "--offload-arch=gfx1151" in call["extra_cuda_cflags"]
        expected = _local_include_closure(shadow_csrc, entry)
        staged = {p.name for p in build.iterdir() if p.is_file()}
        assert expected <= staged, f"{module_name}: missing transitive headers: {expected - staged}"
        for name in expected:
            assert (build / name).read_bytes() == (shadow_csrc / name).read_bytes()
        # Mutating any file in the transitive include closure must change the cache key.
        for name in sorted(expected):
            target = shadow_csrc / name
            orig = target.read_bytes()
            try:
                target.write_bytes(orig + b"\n// digest-probe\n")
                rdna_quant._load.cache_clear()
                mutated = mod._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))
                assert mutated["name"] != call["name"], f"{module_name}: {name} not hashed into extension name"
            finally:
                target.write_bytes(orig)
    finally:
        rdna_quant._load.cache_clear()


def test_python_quantizers_on_rdna_device():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, e2m1_group16_ue4m3_static, fp8_per_token_dynamic

    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if device.gcnArchName.split(":", 1)[0] not in SUPPORTED_RDNA_ARCHS:
        pytest.skip(f"RDNA quantizer test does not target {device.gcnArchName}")
    from experiments.routed_pair_oracle import e2m1_table

    table = e2m1_table("cpu")
    assert table.tolist() == list(E2M1_VALUES)
    contract = json.loads((ROOT / "src/tessera/serving/runtime_contract.json").read_text())
    records = contract["activation_quantizers"]["platforms"]["sm_121"]
    vectors = [v for r in records for v in r["contracts"]["e2m1_group16_ue4m3_static"]["vectors"]]
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.bfloat16, torch.float16):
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
