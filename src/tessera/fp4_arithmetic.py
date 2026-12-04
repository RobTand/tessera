"""Device-specific, default-off qualification for block-scaled FP4 and RDNA WMMA arithmetic.

Finite probes attest a measured implementation model. They are not a universal
hardware proof. The independent reference uses exact represented operands.
"""
from __future__ import annotations

import math
import re
import struct
from fractions import Fraction

from .arithmetic_models import (
    ALIGNMENT_BITS,
    ARITHMETIC_MODELS,
    ATOM_ERROR,
    ArithmeticModel,
    EPSILON,
    FP32_MAX,
    FP4QualificationError,
    GFX1151_WMMA_BF16,
    GFX1151_WMMA_F16,
    GFX1151_WMMA_FOLDED_F16,
    GFX1201_WMMA_BF16,
    GFX1201_WMMA_FOLDED_F16,
    GFX1201_WMMA_FP8,
    INSTRUCTION,
    NVIDIA_SM121_MXF4NVF4,
    PROPERTIES,
    RDNA_ARCHES,
    RDNA_BIAS_CASES,
    RDNA_CANCELLATION_EXPONENTS,
    RDNA_OPCODE_PREFIX,
    RDNA_RECEIPT_MODELS,
    RDNA_RNE_BITS,
    RDNA_STRIX_TIES,
    RDNA_TRIPLES,
    RDNA_WMMA_RECEIPT_SCHEMA,
    arithmetic_models_for,
    get_arithmetic_model,
    rdna_cancellation_bias_bits,
    rdna_cancellation_mask,
    rdna_expected_kernels,
    rdna_strix_residuals,
    require_probe_contract,
    require_silicon_arithmetic_receipt,
    validate_rdna_wmma_receipt,
)

PACKED_STOCK_BOUND_SCHEMA = "tessera.packed_stock_arithmetic_bound.v1"
FP32_UNIT_ROUNDOFF = EPSILON / 2
DIVISION_ERRORS = {n: (1 + FP32_UNIT_ROUNDOFF)**n - 1 for n in (1, 2)}


def _native_atoms(k, device=None):
    if type(k) is not int or k < 64 or k % 64:
        prefix = f"T4 refused on {device}: " if device is not None else ""
        raise FP4QualificationError(prefix + "k must be a positive multiple of the native 64-column atom")
    return k // 64


def require_t4_device_qualification(report, *, device, physical_device, comparison, k, shape):
    """Qualify the explicit primitive or attested stock-reference comparison."""
    _require_actual_shape(shape, k, device)
    _native_atoms(k, device=device)
    contract = require_probe_contract(report, device=device)
    if comparison == "float32_stock_reference":
        require_stock_reference_contract(report, device=device, physical_device=physical_device, k=k, shape=shape)
    elif comparison != "exact_represented_operands":
        raise FP4QualificationError(f"T4 refused on {device}: comparison {comparison} needs uncharacterized fused epilogue or cross-device terms")
    reviews = report.get("reviews", {})
    if report.get("arithmetic_qualified") is not True or reviews.get("kernels_parent") is not True or reviews.get("independent") is not True:
        raise FP4QualificationError(f"T4 refused on {device}: arithmetic qualification awaits the required reviews")
    if not isinstance(physical_device, str) or physical_device not in report.get("physical_devices", []):
        raise FP4QualificationError(f"T4 refused on {device}: no required native probes cover physical device {physical_device}")
    return contract


def _require_output_boundary(report, device, name):
    result = report.get("output_boundaries", {}).get(name, {})
    if result.get("status") != "pass" or type(result.get("cases")) is not int or result["cases"] < 1:
        raise FP4QualificationError(f"T4 refused on {device}: required output boundary {name} failed or is absent")


def derive_attested_fp4_bound(magnitude, *, k, report, device, output_scale=None, output_dtype="float32"):
    """Derive a diagnostic bound from the attested atom inequality.

    M is the exact sum of absolute scaled products. The accumulator starts at
    zero. Scale bytes are UE4M3 codes 0..126. K is a multiple of 64.
    The returned bound compares native output with exact represented arithmetic,
    not with an uncharacterized library GEMM or with the original unquantized
    inputs. Output scale, when present, is an already represented finite FP32
    value. No normalization division occurs in this operation.
    """
    require_probe_contract(report, device=device)
    atoms = _native_atoms(k, device=device)
    if isinstance(magnitude, bool) or not isinstance(magnitude, (int, float, Fraction)):
        raise ValueError("magnitude must be a finite nonnegative exact operand bound")
    if isinstance(magnitude, float) and not math.isfinite(magnitude):
        raise ValueError("magnitude must be finite")
    m = Fraction(magnitude)
    if m < 0:
        raise ValueError("magnitude must be nonnegative")
    factor = (1 + ATOM_ERROR) ** atoms
    if factor * m > FP32_MAX:
        raise ValueError("the native intermediate domain can overflow")
    error = (factor - 1) * m
    boundary = Fraction(0)
    if output_scale is not None:
        _require_output_boundary(report, device, "float32_multiply")
        if isinstance(output_scale, bool) or not isinstance(output_scale, (int, float, Fraction)):
            raise ValueError("output_scale must be an already represented finite float32 value")
        if isinstance(output_scale, float) and not math.isfinite(output_scale):
            raise ValueError("output_scale must be finite")
        scale = Fraction(output_scale)
        try:
            represented = struct.unpack("<f", struct.pack("<f", float(scale)))[0]
        except OverflowError as exc:
            raise ValueError("output_scale is outside the float32 domain") from exc
        if not math.isfinite(represented) or Fraction(represented) != scale:
            raise ValueError("output_scale must be an already represented float32 value")
        # The scalar operation is FP32 multiplication with round to nearest.
        # Subnormal products need the half-minimum-subnormal absolute term.
        scaled_max = abs(scale) * (m + error)
        if scaled_max > FP32_MAX:
            raise ValueError("the output multiplication can overflow")
        boundary = scaled_max * Fraction(1, 1 << 24) + Fraction(1, 1 << 150)
        error = abs(scale) * error + boundary
        m = abs(scale) * m
    if output_dtype == "bfloat16":
        _require_output_boundary(report, device, "bfloat16_conversion")
        # This is the actual fused output boundary, not an input quantizer term.
        bf16_max = Fraction(255) * (1 << 120)
        if m + error > bf16_max:
            raise ValueError("the bfloat16 output boundary can overflow")
        term = (m + error) * Fraction(1, 256) + Fraction(1, 1 << 134)
        boundary += term
        error += term
    elif output_dtype != "float32":
        raise ValueError("output_dtype must be float32 or bfloat16")
    return {"absolute_bound": _outward_float(error), "exact_bound": str(error), "atoms": atoms,
            "atom_error": "(65*2^-35+2^-23)*S", "accumulation_bound": "((1+65*2^-35+2^-23)^(K/64)-1)*M",
            "boundary_term": str(boundary), "normalization_term": "0: represented scale bytes enter the native instruction directly",
            "arithmetic_qualified": False, "scope": "measured implementation contract; exact represented-operand reference"}


STOCK_PROPERTIES = ("activation_division", "ratio_formation", "library_fp32", "magnitude_fp64")

FP64_MMA_INSTRUCTION = "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64"
FP64_CONTRACT_MODEL = "ptx_9_0_f64_fma"
FP64_CONTRACT_URL = "https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma"
FP64_FMA_CONTRACT_URL = "https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#floating-point-instructions-fma"
FP64_BLOCK_WIDTH = 4
FP64_BLOCK_ROUNDINGS = 4
FP64_EPSILON = Fraction(1, 1 << 52)


def _require_actual_shape(shape, k, device):
    if not isinstance(shape, (tuple, list)) or len(shape) != 3 or any(type(value) is not int or value < 1 for value in shape):
        raise FP4QualificationError(f"T4 refused on {device}: an actual stock shape (M,N,K) is required")
    if type(k) is not int or k < 1 or shape[2] != k:
        raise FP4QualificationError(f"T4 refused on {device}: actual stock shape contraction length {shape[2]} differs from k={k}")
    return tuple(shape)


def fp64_magnitude_contract(stock, *, shape, device):
    """Bind the observed double kernels to the normative FMA contract.

    PTX 9.0 defines double matrix multiply/add precision as double FMA
    precision. The four-term instruction has at most four FMA roundings per
    output. A split tree still has K products and at most K-1 nonzero sums.
    Products of the converted float32 operands are exact in binary64.
    """
    if stock.get("magnitude_fp64_model", FP64_CONTRACT_MODEL) != FP64_CONTRACT_MODEL:
        raise FP4QualificationError(f"T4 refused on {device}: unsupported double-precision block model")
    profiles = [row for row in stock.get("profiles", []) if row.get("operation") == "magnitude_fp64" and row.get("shape") == list(shape)]
    if not profiles:
        raise FP4QualificationError(f"T4 refused on {device}: no double-precision profile covers the actual stock shape {shape}")
    return _fp64_block_contract(shape[2], (kernel for row in profiles for kernel in row.get("kernels", [])), device)


def _fp64_block_contract(k, kernels, device):
    matched = []
    arithmetic = False
    for kernel in kernels:
        lower = kernel.lower()
        if "cutlass_80_tensorop_d884gemm" in lower:
            arithmetic = True
            matched.append({"kernel": kernel, "instruction": FP64_MMA_INSTRUCTION, "block_width": 4, "roundings_max": 4})
        elif "dgemm_largek" in lower or ("internal::gemvx::kernel" in lower and "double" in lower):
            arithmetic = True
            matched.append({"kernel": kernel, "instruction": "fma.f64 or add.f64", "block_width": 1, "roundings_max": 1})
        elif lower == "memset (device)" or "scal_kernel<double, double" in lower:
            matched.append({"kernel": kernel, "instruction": "exact zero initialization or unit scaling", "roundings_max": 0})
        else:
            raise FP4QualificationError(f"T4 refused on {device}: unsupported double-precision kernel {kernel}")
    if not arithmetic:
        raise FP4QualificationError(f"T4 refused on {device}: the double profile has no supported arithmetic kernel")
    return {"model": FP64_CONTRACT_MODEL, "basis": "normative instruction contract, not the six positive patterns",
        "precision_bits": 53, "source": FP64_CONTRACT_URL, "scalar_source": FP64_FMA_CONTRACT_URL,
        "block_width": FP64_BLOCK_WIDTH, "roundings_per_block_max": FP64_BLOCK_ROUNDINGS,
        "block_inequality": "|MMA(C,A,B)-(C+sum_0^3 A_i*B_i)| <= gamma(4,2^-52)*(|C|+sum_0^3 |A_i*B_i|)",
        "roundings_per_contraction_term_max": 1, "whole_dot_roundings_max": k,
        "roundoff": "2^-52", "matched_kernels": matched}


def _magnitude_rounding_steps(k, contract):
    width = contract["block_width"]
    return (k // width) * contract["roundings_per_block_max"]


def require_stock_reference_contract(report, *, device, physical_device, k, shape):
    shape = _require_actual_shape(shape, k, device)
    require_probe_contract(report, device=device)
    _require_output_boundary(report, device, "float32_multiply")
    stock = report.get("stock_reference", {})
    for name in STOCK_PROPERTIES:
        result = stock.get("properties", {}).get(name, {})
        if result.get("status") != "pass" or type(result.get("cases")) is not int or result["cases"] < 1:
            raise FP4QualificationError(f"T4 refused on {device}: required stock-reference term {name} failed or is absent")
    if physical_device not in stock.get("physical_devices", []):
        raise FP4QualificationError(f"T4 refused on {device}: the stock reference is not attested on physical device {physical_device}")
    if stock.get("input_global_scale") != 896 or stock.get("allow_tf32") is not False:
        raise FP4QualificationError(f"T4 refused on {device}: unsupported stock-reference configuration")
    if list(shape) not in stock.get("reference_shapes", []):
        raise FP4QualificationError(f"T4 refused on {device}: the stock reference shape {shape} is uncharacterized")
    for name in ("activation_division_steps", "ratio_formation_steps"):
        if type(stock.get(name)) is not int or stock[name] not in DIVISION_ERRORS:
            raise FP4QualificationError(f"T4 refused on {device}: unsupported division model {name}")
    if stock.get("library_fp32_precision") != 24 or stock.get("magnitude_fp64_precision") != 53:
        raise FP4QualificationError(f"T4 refused on {device}: unsupported library precision")
    stock = dict(stock)
    stock["magnitude_fp64_contract"] = fp64_magnitude_contract(stock, shape=shape, device=device)
    return stock


def _gamma_exact(steps, epsilon):
    product = steps * epsilon
    if product >= 1:
        raise ValueError("the library error depth has no finite gamma denominator")
    return product / (1 - product)


def _outward_float(value):
    rounded = float(value)
    return math.nextafter(rounded, math.inf) if Fraction(rounded) < value else rounded


def stock_magnitude_upper(measured, *, k, report, device, physical_device, shape):
    """Inflate the actual positive binary64 contraction, not a fitted screen."""
    stock = require_stock_reference_contract(report, device=device, physical_device=physical_device, k=k, shape=shape)
    if type(k) is not int or k < 128 or k % 128:
        raise ValueError("the packed reader requires a positive 128-column contraction")
    if isinstance(measured, bool) or not isinstance(measured, (int, float, Fraction)):
        raise ValueError("the measured magnitude must be a finite nonnegative scalar")
    if isinstance(measured, float) and not math.isfinite(measured):
        raise ValueError("the measured magnitude must be finite")
    value = Fraction(measured)
    if value < 0:
        raise ValueError("the measured magnitude must be nonnegative")
    gamma = _gamma_exact(_magnitude_rounding_steps(k, stock["magnitude_fp64_contract"]), FP64_EPSILON)
    if gamma >= 1:
        raise ValueError("the positive magnitude cannot establish an upper bound")
    return _outward_float(value / (1 - gamma))


def derive_packed_stock_bound(magnitude_upper, *, k, global_scale, report, device, physical_device, shape, input_global_scale=896):
    """Bound the original normalized FP32 stock-reference comparison.

    The four stock terms use their targeted contracts. Both sides share the
    represented activation codes and group scales. The power-of-two weight
    global makes stock weight formation exact within the stated normal domain.
    """
    stock = require_stock_reference_contract(report, device=device, physical_device=physical_device, k=k, shape=shape)
    if input_global_scale != 896:
        raise ValueError("the attested activation global is exactly 896")
    if type(k) is not int or k < 128 or k % 128:
        raise ValueError("the packed reader requires a positive 128-column contraction")
    if isinstance(global_scale, bool) or not isinstance(global_scale, (int, float, Fraction)):
        raise ValueError("the weight global must be a finite positive power of two")
    if isinstance(global_scale, float) and not math.isfinite(global_scale):
        raise ValueError("the weight global must be finite")
    g = Fraction(global_scale)
    if g <= 0 or g.numerator & (g.numerator - 1) or g.denominator & (g.denominator - 1):
        raise ValueError("the weight global must be a positive power of two")
    exponent = g.numerator.bit_length() - g.denominator.bit_length()
    if isinstance(magnitude_upper, bool) or not isinstance(magnitude_upper, (int, float, Fraction)):
        raise ValueError("the operand magnitude must be a finite nonnegative upper bound")
    if isinstance(magnitude_upper, float) and not math.isfinite(magnitude_upper):
        raise ValueError("the operand magnitude must be finite")
    m = Fraction(magnitude_upper)
    if m < 0:
        raise ValueError("the operand magnitude must be nonnegative")
    contract = stock["magnitude_fp64_contract"]
    absolute, terms = _stock_terms(m, k, exponent, DIVISION_ERRORS[stock["activation_division_steps"]],
                                  DIVISION_ERRORS[stock["ratio_formation_steps"]], contract)
    return {"atol": absolute, "rtol": 0.0}, {
        "schema": PACKED_STOCK_BOUND_SCHEMA, "status": "attested_contract_pending_reviews",
        "arithmetic_qualified": False, "native_arithmetic_qualified": False,
        "bound": "[((1+rho_ratio)*(1+eta)^L*(1+u32)-1+rho_div)/(1-rho_div)+gamma(2K,epsilon32)]*M_upper",
        "weight_formation_error": "0: exact normal power-of-two stock weight formation",
        "subnormal_allowance": "0: the supported lattice keeps every nonzero intermediate normal",
        "device": device, "physical_device": physical_device, "supported_comparison": "float32_stock_reference",
        **terms}


def _stock_terms(m, k, exponent, division, ratio, contract):
    if type(exponent) is not int or not -73 <= exponent <= 116:
        raise ValueError("weight_global_exponent is outside the normal finite domain")
    u = FP32_UNIT_ROUNDOFF
    reference = _gamma_exact(2 * k, EPSILON)
    atoms = _native_atoms(k)
    native = (1 + ATOM_ERROR) ** atoms - 1
    ideal_magnitude = m / (1 - division)
    native_scaled = (1 + ratio) * (1 + native) * (1 + u) - 1
    coefficient = (native_scaled + division) / (1 - division) + reference
    if (1 + reference) * m > FP32_MAX:
        raise ValueError("the stock-reference intermediate domain can overflow")
    if (1 + native) * ideal_magnitude * 896 / Fraction(2) ** exponent > FP32_MAX:
        raise ValueError("the unnormalized native intermediate domain can overflow")
    if (1 + ratio) * (1 + native) * ideal_magnitude > FP32_MAX:
        raise ValueError("the native output multiplication can overflow")
    roundings = _magnitude_rounding_steps(k, contract)
    bound = coefficient * m
    return _outward_float(bound), {
        "exact_bound": str(bound), "exact_coefficient": str(coefficient),
        "native_atoms": atoms, "native_coefficient": str(native),
        "activation_division": str(division), "ratio_formation": str(ratio),
        "reference_gamma": str(reference), "reference_steps": 2 * k,
        "magnitude_gamma": str(_gamma_exact(roundings, FP64_EPSILON)), "magnitude_roundings_max": roundings,
        "magnitude_block_contract": contract, "output_multiplication_roundoff": str(u),
        "weight_global_exponent": exponent, "operand_magnitude_upper": _outward_float(m),
    }


def _receipt_fraction(receipt, field):
    value = receipt.get(field)
    if type(value) is not str or not re.fullmatch(r"(0|[1-9][0-9]*)(/[1-9][0-9]*)?", value):
        raise ValueError(f"{field} must be a nonnegative exact fraction")
    return Fraction(value)


def _same_term(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same_term(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same_term(a, b) for a, b in zip(actual, expected))
    return actual == expected


def require_derived_stock_qualification(bound, *, device, physical_device):
    """Recompute the numeric evidence of a diagnostic packed-stock receipt."""
    prefix = f"T4 refused on {device}: "
    if not isinstance(bound, dict) or bound.get("schema") != PACKED_STOCK_BOUND_SCHEMA:
        raise FP4QualificationError(prefix + "packed stock arithmetic bound is absent; "
                                    "a fixed tolerance never qualifies")
    if not isinstance(device, str) or not device or bound.get("device") != device:
        raise FP4QualificationError(prefix + "bound device evidence differs from this device")
    if not isinstance(physical_device, str) or not physical_device or bound.get("physical_device") != physical_device:
        raise FP4QualificationError(prefix + "bound physical-device evidence differs")
    if (bound.get("status") != "attested_contract_pending_reviews"
            or bound.get("arithmetic_qualified") is not False or bound.get("native_arithmetic_qualified") is not False
            or bound.get("supported_comparison") != "float32_stock_reference"):
        raise FP4QualificationError(prefix + "the packed stock receipt must be diagnostic and pending reviews")
    atoms, exponent = bound.get("native_atoms"), bound.get("weight_global_exponent")
    if type(atoms) is not int or atoms <= 0 or atoms % 2:
        raise FP4QualificationError(prefix + "native_atoms must describe whole 128-column packed blocks")
    k = 64 * atoms
    if type(bound.get("reference_steps")) is not int or bound["reference_steps"] != 2 * k:
        raise FP4QualificationError(prefix + "reference_steps must equal twice the contraction length")
    try:
        # M can be an exact rational. Only its outward-rounded float is recorded.
        coefficient = _receipt_fraction(bound, "exact_coefficient")
        magnitude = _receipt_fraction(bound, "exact_bound") / coefficient
        block = bound["magnitude_block_contract"]
        kernels = [row["kernel"] for row in block["matched_kernels"]]
        contract = _fp64_block_contract(k, kernels, device)
        errors = {str(error): error for error in DIVISION_ERRORS.values()}
        absolute, terms = _stock_terms(magnitude, k, exponent, errors[bound["activation_division"]],
                                      errors[bound["ratio_formation"]], contract)
        if "atol" in bound or "rtol" in bound:
            terms.update(atol=absolute, rtol=0.0)
        for field, expected in terms.items():
            if not _same_term(bound[field], expected):
                raise ValueError(f"inconsistent {field}")
    except (KeyError, TypeError, AttributeError, ValueError, ArithmeticError) as exc:
        raise FP4QualificationError(prefix + f"invalid derived stock evidence: {exc}") from exc
    return bound


def check_packed_stock_arithmetic(actual, expected, magnitude_upper, *, k, global_scale, report, physical_device, input_global_scale=896):
    import torch
    if actual.dtype != torch.float32 or expected.dtype != torch.float32:
        raise ValueError("the packed stock comparison requires float32 output tensors")
    if actual.shape != expected.shape or actual.dim() != 2 or actual.numel() == 0:
        raise ValueError("the packed stock comparison requires equal nonempty output shapes")
    shape = (actual.shape[0], actual.shape[1], k)
    allowance, receipt = derive_packed_stock_bound(magnitude_upper, k=k, global_scale=global_scale,
        report=report, device=report["device"]["device"], physical_device=physical_device,
        shape=shape, input_global_scale=input_global_scale)
    require_derived_stock_qualification(receipt, device=report["device"]["device"],
                                        physical_device=physical_device)
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("the packed stock comparison requires finite outputs")
    measured_error = float((actual.double() - expected.double()).abs().max())
    error = _outward_float(Fraction(measured_error) / (1 - Fraction(1, 1 << 53)))
    if error > allowance["atol"]:
        raise FP4QualificationError(f"T4 refused on {report['device']['device']}: packed stock-reference error {error} exceeds {allowance['atol']}")
    receipt["max_abs_error"] = error
    receipt.update(allowance)
    return receipt


def derive_model_bound(magnitude, *, k: int, identity: str, receipt, device: str | None = None,
                       output_scale=None, output_dtype: str = "float32", expected_source_sha256=None):
    """Derive a per-instruction accumulation bound from an attested silicon receipt."""
    model = require_silicon_arithmetic_receipt(
        receipt, identity=identity, device=device, expected_source_sha256=expected_source_sha256
    )
    if identity == NVIDIA_SM121_MXF4NVF4:
        target = device if device is not None else receipt["device"]["device"]
        out = derive_attested_fp4_bound(
            magnitude, k=k, report=receipt, device=target, output_scale=output_scale, output_dtype=output_dtype
        )
        return {**out, "arithmetic_identity": model.identity, "platform": model.platform, "instruction": model.instruction}
    if output_scale is not None:
        raise FP4QualificationError(
            f"{model.identity}: output_scale requires an attested float32_multiply output boundary, "
            f"which {model.receipt_schema} does not carry"
        )
    if output_dtype != "float32":
        raise FP4QualificationError(
            f"{model.identity}: output_dtype={output_dtype!r} requires an attested output-conversion boundary, "
            f"which {model.receipt_schema} does not carry"
        )
    if type(k) is not int or k < model.k_atom or k % model.k_atom:
        raise FP4QualificationError(
            f"{model.identity}: k must be a positive multiple of the native {model.k_atom}-column atom"
        )
    if isinstance(magnitude, bool) or not isinstance(magnitude, (int, float, Fraction)):
        raise ValueError("magnitude must be a finite nonnegative exact operand bound")
    if isinstance(magnitude, float) and not math.isfinite(magnitude):
        raise ValueError("magnitude must be finite")
    m = Fraction(magnitude)
    if m < 0:
        raise ValueError("magnitude must be nonnegative")
    atoms = k // model.k_atom
    factor = (1 + model.atom_error) ** atoms
    if factor * m > FP32_MAX:
        raise ValueError("the native intermediate domain can overflow")
    error = (factor - 1) * m
    return {
        "arithmetic_identity": model.identity,
        "platform": model.platform,
        "instruction": model.instruction,
        "absolute_bound": _outward_float(error),
        "exact_bound": str(error),
        "atoms": atoms,
        "atom_error": model.atom_error_formula,
        "accumulation_bound": model.accumulation_bound_formula,
        "boundary_term": "0",
        "arithmetic_qualified": False,
        "scope": "measured implementation contract; exact represented-operand reference",
    }

