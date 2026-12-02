"""Shared fixtures for kda probe gate tests."""
from __future__ import annotations
import importlib.util
import hashlib
from pathlib import Path
import pytest


@pytest.fixture
def probe():
    path = Path(__file__).resolve().parents[1] / "experiments/kda/conv_gate.py"
    spec = importlib.util.spec_from_file_location("kda_conv_gate_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ex2_control(probe, tmp_path):
    # Three actual rows from the banked GPU control: +tiny, -tiny, and a
    # positive accumulator whose exponential is subnormal. Files stand in
    # for binding validation only; these CPU tests claim no CUDA execution.
    module = tmp_path / "control.so"
    module.write_bytes(b"CPU identity fixture")
    sass = tmp_path / "control.sass"
    sass.write_bytes(b"CPU SASS identity fixture")
    return {"schema": "tessera.kda_ex2_control.v1", "finite_accumulator_count": 3,
            "all_accumulators_finite": True,
            "raw_fp32_bits": [
                [1, -2147483647, 1065353216, 1065353216, 1073741824, 1073741824, 0, 0],
                [-2147483647, 1, 1065353216, 1065353216, 1073741824, 1073741824, -2147483648, -2147483648],
                [1118766345, -1023639552, 7053949, 0, 1065353216, 1065353216, 1118766345, 1118766345]],
            "raw_bf16_bits": [[0, 0], [-32768, -32768], [17071, 17071]],
            "ex2": {"bit_equal": False, "bits_differing": 1},
            "denominator": {"bit_equal": True, "bits_differing": 0},
            "output_fp32": {"bit_equal": True, "bits_differing": 0},
            "output_bf16": {"bit_equal": True, "bits_differing": 0},
            "input_subnormal_count": 2, "input_subnormal_ex2_is_one_both": True,
            "changed_ex2_is_subnormal_flushed_to_positive_zero": True,
            "ptx_source_sha256": hashlib.sha256(probe.KDA_CONV_PTX_SRC.encode()).hexdigest(),
            "cuda_flags": ["-O3"], "compiled_module": str(module),
            "compiled_module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
            "sass": {"path": str(sass), "sha256": hashlib.sha256(sass.read_bytes()).hexdigest()}}


def _cmp(n):
    return {"bit_equal": n == 0, "bits_differing": n}


def _screen(probe, tmp_path):
    """CPU policy stand-in: complete roster and internally consistent comparisons."""
    cases = []
    for layout in ("SD", "DS"):
        for state_len in (probe.KDA_WIDTH - 1, probe.KDA_WIDTH + 2):
            for name, lens, has, *_ in probe.KDA_PTX_CASES:
                row = {"layout": layout, "state_len": state_len, "case": name,
                       "lens": list(lens), "has": list(has)}
                for mode, label in probe.KDA_PTX_MODES.items():
                    output = int(mode in (1, 3) or (mode == 4 and state_len == 6))
                    state = int(mode in (4, 5) and state_len == 6)
                    row[label] = dict(_cmp(output), qkv={"q": _cmp(output), "k": _cmp(0), "v": _cmp(0)},
                                      conv_state=_cmp(state))
                    if mode:
                        row[label].update(vs_candidate=_cmp(output), state_vs_candidate=_cmp(state))
                cases.append(row)
    return {"gate_contract": "tessera.kda_conv_screen.v2", "p": probe.KDA_P, "width": probe.KDA_WIDTH,
            "served_bit_equal_all": True, "served_output_bit_equal_all": True,
            "served_conv_state_bit_equal_all": True, "cases": cases,
            "mutants_seen": {name: mode != 2 for mode, name in probe.KDA_PTX_MODES.items() if mode},
            "ex2_equivalence": _ex2_control(probe, tmp_path)}
