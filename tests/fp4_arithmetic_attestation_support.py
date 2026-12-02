"""Shared fixtures for fp4 arithmetic attestation tests."""
from tessera.fp4_arithmetic import INSTRUCTION, PROPERTIES


def fixture_report():
    return {"schema": "tessera.fp4_mma_attestation.v1", "instruction": INSTRUCTION,
            "device": {"device": "CPU test fixture"}, "harness_status": "pass",
            "properties": {name: {"status": "pass", "cases": 1} for name in PROPERTIES},
            "contract": {"alignment_bits_min": 36, "atom_summands": 65,
                         "scaled_product_error": "0", "atom_error": "(65*2^-35+2^-23)*S"},
            "output_boundaries": {name: {"status": "pass", "cases": 1} for name in ("float32_multiply", "bfloat16_conversion")},
            "physical_devices": ["fixture-device"],
            "arithmetic_qualified": False,
            "reviews": {"kernels_parent": False, "independent": False}}


def stock_fixture_report():
    report = fixture_report()
    report["stock_reference"] = {"properties": {name: {"status": "pass", "cases": 1} for name in ("activation_division", "ratio_formation", "library_fp32", "magnitude_fp64")},
        "physical_devices": ["fixture-device"], "input_global_scale": 896, "allow_tf32": False,
        "activation_division_steps": 1, "ratio_formation_steps": 1,
        "library_fp32_precision": 24, "magnitude_fp64_precision": 53,
        "reference_shapes": [[1, 64, 256], [16, 64, 256]],
        "magnitude_fp64_model": "ptx_9_0_f64_fma",
        "profiles": [{"operation": "magnitude_fp64", "shape": [m, 64, 256], "kernels": ["void cutlass::Kernel2<cutlass_80_tensorop_d884gemm_32x32_16x5_tn_align1>()"]} for m in (1, 16)]}
    return report


def packed_shapes_fixture_report(*shapes):
    """The stock fixture plus profiles and reference shapes for ``shapes``."""
    report = stock_fixture_report()
    stock = report["stock_reference"]
    for shape in shapes:
        if list(shape) not in stock["reference_shapes"]:
            stock["reference_shapes"].append(list(shape))
        stock["profiles"].append({"operation": "magnitude_fp64", "shape": list(shape),
            "kernels": ["void cutlass::Kernel2<cutlass_80_tensorop_d884gemm_32x32_16x5_tn_align1>()"]})
    return report
