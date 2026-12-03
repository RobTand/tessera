"""Build the host RDNA quantizer probe for the contract tests."""
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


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
