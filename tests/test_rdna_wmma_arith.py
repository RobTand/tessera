"""Check the RDNA arithmetic receipt with independent CPU controls."""
import copy
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

DRIVER = Path(__file__).resolve().parent / "csrc/check_rdna_wmma_arith.py"
SUITE = Path(__file__).resolve().parents[1] / "experiments/bench_rdna_suite.py"


def control(arch, live):
    kinds = ["f16", "bf16"] + (["fp8_fp8"] if arch == "gfx1201" else [])
    kernels = {}
    for kind in [*kinds, "folded_f16"]:
        op = "v_wmma_f32_16x16x16_" + kind.removeprefix("folded_")
        kernels[kind] = dict(vgprs=12, sgprs=16, private_bytes=0, sgpr_spills=0, vgpr_spills=0, isa=[op])
    for dtype in ("bf16", "f16"):
        for quant, isa in [("fp8", ["load128", "store64"]), ("e2m1", ["load64", "store16"])]:
            kernels[f"{quant}_{dtype}"] = dict(vgprs=48, sgprs=24, private_bytes=0, sgpr_spills=0,
                                                vgpr_spills=0, isa=isa)
    receipt = dict(schema="tessera.rdna-wmma-arith-receipt.v1", arch=arch,
                   mode="live" if live else "compile-only", compiler="AMD clang version 21.0.0",
                   code_object_sha256="ab" * 32, kernels=kernels)
    if live:
        receipt["device"] = dict(arch=arch, name="RX 9070 XT", wave_size=32)
        probes = receipt["probes"] = {}
        for kind in kinds:
            group = 8 if kind == "fp8_fp8" else 4
            mask = sum(1 << n for n, (i, j, k) in enumerate(itertools.permutations(range(16), 3))
                       if k // group > max(i, j) // group).to_bytes(420, "little").hex()
            probes[kind] = dict(rounding_f32_bits=[0x4b800000, 0x4b800002, 0xcb800000, 0xcb800002],
                                alignment_bits=25, retained_gaps=list(range(25)), lost_gaps=list(range(25, 35)),
                                k_groups=[list(range(i, i + group)) for i in range(0, 16, group)],
                                cancellation_a_exact=3360,
                                cancellation_b={str(p): dict(exact=448 if group == 8 else 800, mask=mask)
                                                for p in (-10, -14, -18)})
        if "fp8_fp8" in probes:
            probes["fp8_fp8"].update(subnormal_pairs_exact=196, subnormal_controls_exact=56,
                                 negative_zero_exact=508, nan_f32_bits=[0x7fc00001] * 8)
        probes["folded_f16"] = dict(unsigned_conversion_exact=2032, signed_conversion_exact=4064,
                                    unsigned_wmma_exact=2032, signed_wmma_exact=4064, nan_cases=32)
    return receipt


def test_receipt_scope_and_mutations():
    from csrc.check_rdna_wmma_arith import validate

    live = control("gfx1201", True)
    validate(live, arch="gfx1201", mode="live")
    for path, value in [
        (("schema",), "v0"), (("code_object_sha256",), "abc"), (("compiler",), ""),
        (("device", "arch"), "gfx1151"), (("device", "wave_size"), 64),
        (("kernels", "f16", "isa"), []), (("kernels", "folded_f16", "vgpr_spills"), 1),
        (("kernels", "e2m1_bf16", "private_bytes"), 4), (("kernels", "fp8_f16", "sgpr_spills"), 2),
        (("kernels", "fp8_bf16", "isa"), ["store64"]), (("kernels", "bf16", "vgprs"), 0),
        (("probes", "fp8_fp8", "subnormal_pairs_exact"), 195),
        (("probes", "fp8_fp8", "negative_zero_exact"), 507),
        (("probes", "fp8_fp8", "nan_f32_bits"), [0x7f800001] * 8),
        (("probes", "folded_f16", "signed_conversion_exact"), 4063),
        (("probes", "f16", "alignment_bits"), 36), (("probes", "f16", "lost_gaps"), []),
        (("probes", "bf16", "rounding_f32_bits"), [0] * 4),
        (("probes", "f16", "cancellation_a_exact"), 3359),
        (("probes", "fp8_fp8", "k_groups"), [list(range(16))]),
        (("probes", "bf16", "cancellation_b", "-14", "mask"),
         live["probes"]["bf16"]["cancellation_b"]["-14"]["mask"][::-1]),
    ]:
        broken = copy.deepcopy(live)
        node = broken
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            validate(broken, arch="gfx1201", mode="live")
    for arch in ("gfx1151", "gfx1201"):
        compiled = control(arch, False)
        validate(compiled, arch=arch, mode="compile-only")
        for field in ("device", "probes"):
            with pytest.raises(ValueError):
                validate({**compiled, field: live[field]}, arch=arch, mode="compile-only")
        with pytest.raises(ValueError):
            validate(compiled, arch=arch, mode="live")
    with pytest.raises(ValueError):
        validate(control("gfx1151", True), arch="gfx1151", mode="live")


@pytest.mark.parametrize("args,reason", [
    (["gfx1200", "--json-out", "receipt"], "invalid choice"),
    (["gfx1151", "--json-out", "receipt"], "compile-only"),
    (["gfx1201"], "--json-out"),
])
def test_probe_cli_refuses_invalid_scope(args, reason, tmp_path):
    p = subprocess.run([sys.executable, DRIVER, *args], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 2 and reason in p.stderr
    assert not (tmp_path / "receipt").exists()


@pytest.mark.parametrize("mib", ["0", "64", "65", "nan"])
def test_benchmark_refuses_unsafe_limit(mib, tmp_path):
    p = subprocess.run([sys.executable, SUITE, "--max-live-mib", mib, "--json-out", "b.json",
                        "--markdown-out", "b.md"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 2 and "--max-live-mib" in p.stderr
    assert not (tmp_path / "b.json").exists()


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
def test_compiled_code_object(arch, tmp_path):
    from csrc.check_rdna_wmma_arith import validate

    if not shutil.which("hipcc"):
        pytest.skip("requires the ROCm HIP compiler and LLVM tools")
    path = tmp_path / "receipt.json"
    subprocess.run([sys.executable, DRIVER, arch, "--compile-only", "--json-out", path], check=True)
    validate(json.loads(path.read_text()), arch=arch, mode="compile-only")


def test_live_code_object(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available() or (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201"):
        pytest.skip("requires live ROCm gfx1201 silicon")
    from csrc.check_rdna_wmma_arith import validate

    path = tmp_path / "receipt.json"
    subprocess.run([sys.executable, DRIVER, "gfx1201", "--json-out", path], check=True)
    validate(json.loads(path.read_text()), arch="gfx1201", mode="live")
