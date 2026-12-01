"""Check the RDNA host implementation against the wire codecs and recorded groups."""
import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from tessera.fp8 import E4M3FN_NAN_BYTES, e4m3fn_decode

ROOT = Path(__file__).resolve().parents[1]


def test_host_primitives_match_codebooks_and_published_groups(tmp_path):
    from experiments.routed_pair_oracle import E2M1_VALUES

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
        nibble = (-1 if b & 8 else 1) * E2M1_VALUES[b & 7]
        assert nibble_half == int.from_bytes(struct.pack(">e", nibble), "big")
        assert e4m3fn_decode(nibble_byte) == nibble
        assert nibble_byte >> 7 == (b >> 3) & 1
    for vector, result in zip(vectors, rows[256:]):
        assert result == [vector["stored_scale"], *vector["codes"]], vector["id"]


def test_python_interface_refuses_cpu_inputs():
    import torch
    from tessera.rdna_quant import e2m1_group16_ue4m3_static, fp8_per_token_dynamic

    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    for func, args in [(fp8_per_token_dynamic, ()), (e2m1_group16_ue4m3_static, (1.0,))]:
        with pytest.raises((RuntimeError, ValueError), match="ROCm"):
            func(x, *args)
