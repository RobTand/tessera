"""Check ROCm generator provenance and CLI policy without a device."""
import copy
import importlib.metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tessera.metadata import FP8_T2, NVFP4_ACTIVATION_CONTRACT
from tessera.serving.activation_attestation import ROW_TERM_OPS_BY_BACKEND
from tessera.serving.contract import load_serving_contract

ROCM_IMAGE = "example/rocm@sha256:" + "a" * 64


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


@pytest.fixture
def rocm_emission(contract, monkeypatch, tmp_path):
    from experiments import attest_activation_quantizer as generator

    arch = "gfx1151"
    entries = contract["activation_quantizers"]["platforms"]["sm_121"]
    vectors = copy.deepcopy(next(e["contracts"][FP8_T2]["vectors"] for e in entries
                                 if FP8_T2 in e["contracts"]))
    for vector in vectors:
        vector.update(backend="rocm", op=ROW_TERM_OPS_BY_BACKEND["rocm"][FP8_T2])
    props = SimpleNamespace(name="synthetic AMD device", gcnArchName=arch)

    def properties(device):
        assert device == 1
        return props

    torch = SimpleNamespace(__version__="2.12+rocm",
                            version=SimpleNamespace(hip="7.2"),
                            cuda=SimpleNamespace(current_device=lambda: 1, get_device_properties=properties))
    monkeypatch.setitem(sys.modules, "torch", torch)
    only_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if str(path) == "/sys/module/amdgpu/version":
            raise FileNotFoundError(path)
        return only_read_text(path, *args, **kwargs)

    def check_output(command, **kwargs):
        assert command == ["rocm-smi", "--showdriverversion"]
        return "\nDriver version: 7.2.10\n"

    def version(package):
        pytest.fail(f"unexpected package version lookup for {package}")

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(generator.subprocess, "check_output", check_output)
    monkeypatch.setattr(importlib.metadata, "version", version)
    generated = generator._generated(None, arch)
    assert generated["image"] is generated["vllm"] is None
    assert generated["gcn_arch"] == arch
    assert generated["driver"] == "7.2.10"
    assert "compute_capability" not in generated

    monkeypatch.setattr(generator, "row_term_vectors", lambda name: {FP8_T2: vectors}[name])
    packaged = copy.deepcopy(contract)
    monkeypatch.setattr(generator, "_packaged", lambda: packaged)
    out = tmp_path / "receipt.json"
    args = ["--platform", arch, "--contract", FP8_T2]
    assert generator.main(["emit", *args, "--out", str(out)]) == 0
    emitted = json.loads(out.read_text())["platforms"][arch]
    assert emitted == {"generated": generated, "contracts": {FP8_T2: {"vectors": vectors}}}
    return generator, packaged["activation_quantizers"]["platforms"], emitted, args


def test_rocm_generator_emits_and_verifies_bare_metal(rocm_emission, capsys):
    generator, entries, emitted, args = rocm_emission
    entries["gfx1151"] = [dict(emitted, generated=dict(emitted["generated"], image=ROCM_IMAGE, vllm="0.30"))]
    assert generator.main(["verify", *args]) == 2
    assert "bare-metal ROCm" in capsys.readouterr().err
    entries["gfx1151"] = [emitted]
    assert generator.main(["verify", *args]) == 0
    output = capsys.readouterr().out
    assert "bare-metal ROCm" in output
    assert "generated on None" not in output


@pytest.mark.parametrize("status,rc", [("pass", 0), ("fail", 1), ("error", 2)])
def test_rocm_verification_writes_verdict(rocm_emission, tmp_path, capsys, status, rc):
    generator, entries, emitted, args = rocm_emission
    published = copy.deepcopy(emitted)
    vectors = published["contracts"][FP8_T2]["vectors"]
    ids = [v["id"] for v in vectors]
    if rc == 1:
        for vector in vectors:
            vector["kernel_build"] = "sha256:" + "b" * 64
    entries["gfx1151"] = [published] if rc < 2 else []
    out = tmp_path / "verdict.json"
    assert generator.main(["verify", *args, "--verdict-json", str(out)]) == rc
    assert json.loads(out.read_text()) == {
        "status": status, "exit_code": rc, "platform": "gfx1151", "contract": FP8_T2,
        "image": None, "vectors": len(vectors) if rc < 2 else 0,
        "matched": ["bare-metal ROCm"] if rc == 0 else [],
        "differing": {"bare-metal ROCm": ids} if rc == 1 else {},
    }
    if rc == 1:
        assert "bare-metal ROCm" in capsys.readouterr().err


def test_verify_writes_error_verdict_for_missing_image(contract, monkeypatch, tmp_path):
    from experiments import attest_activation_quantizer as generator

    monkeypatch.setattr(generator, "_packaged", lambda: contract)
    out = tmp_path / "verdict.json"
    with pytest.raises(SystemExit) as exc:
        generator.main(["verify", "--platform", "sm_121", "--verdict-json", str(out)])
    assert exc.value.code == 2
    assert json.loads(out.read_text()) == {
        "status": "error", "exit_code": 2, "platform": "sm_121",
        "contract": NVFP4_ACTIVATION_CONTRACT, "image": None, "vectors": 0,
        "matched": [], "differing": {},
    }


def test_verify_writes_error_verdict_when_capture_fails(rocm_emission, monkeypatch, tmp_path, capsys):
    generator, entries, emitted, args = rocm_emission
    entries["gfx1151"] = [emitted]

    def fail_capture(*args):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(generator, "_block", fail_capture)
    out = tmp_path / "verdict.json"
    assert generator.main(["verify", *args, "--verdict-json", str(out)]) == 2
    assert "capture failed" in capsys.readouterr().err
    assert json.loads(out.read_text()) == {
        "status": "error", "exit_code": 2, "platform": "gfx1151",
        "contract": FP8_T2, "image": None, "vectors": 0,
        "matched": [], "differing": {},
    }


@pytest.mark.parametrize("source,value", [
    ("sysfs", "6.18.4"), ("rocm-smi", "7.2.10"), ("kernel", "7.2.10-void-hardened"),
])
def test_rocm_driver_provenance(monkeypatch, source, value):
    from experiments import attest_activation_quantizer as generator

    def read_text(path):
        assert str(path) == "/sys/module/amdgpu/version"
        if source == "kernel":
            raise FileNotFoundError(path)
        return f"  {value}\n" if source == "sysfs" else "  "

    def command(args, *, text):
        assert source != "sysfs"
        assert args == ["rocm-smi", "--showdriverversion"] and text
        return f"Driver version: {value}\n" if source == "rocm-smi" else "Driver version: "

    def release():
        assert source == "kernel"
        return f" {value} "

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(generator.subprocess, "check_output", command)
    monkeypatch.setattr(generator.host_platform, "release", release)
    assert generator._rocm_driver() == value


@pytest.mark.parametrize("command", ["emit", "verify"])
@pytest.mark.parametrize("arch,name,image_backed", [
    ("gfx9999", FP8_T2, False), ("sm_121", FP8_T2, False), ("gfx1151", NVFP4_ACTIVATION_CONTRACT, False), ("gfx1151", FP8_T2, True),
])
def test_generator_requires_image_except_for_bare_metal_row_terms(
        contract, monkeypatch, tmp_path, capsys, command, arch, name, image_backed):
    from experiments import attest_activation_quantizer as generator

    packaged = copy.deepcopy(contract)
    if image_backed:
        packaged["lane_eligibility"]["platforms"][arch]["serve_image"] = ROCM_IMAGE
    monkeypatch.setattr(generator, "_packaged", lambda: packaged)
    monkeypatch.setattr(generator, "_block", lambda *_: pytest.fail("invalid scope reached device capture"))
    args = [command, "--platform", arch, "--contract", name]
    if command == "emit":
        args += ["--out", str(tmp_path / "receipt.json")]
    with pytest.raises(SystemExit) as exc:
        generator.main(args)
    assert exc.value.code == 2
    assert "requires --image" in capsys.readouterr().err
