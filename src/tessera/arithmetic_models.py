"""Per-platform arithmetic identity registry and silicon receipt validators (#1841).

Pure stdlib leaf module below ``tessera.fp4_arithmetic``, ``tessera.serving.contract``,
and ``tests/csrc/check_rdna_wmma_arith.py``. Finite probes attest a measured
implementation model; they are not a universal hardware proof.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import itertools
import math
import re
import struct
from types import MappingProxyType
from typing import Mapping

INSTRUCTION = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
RDNA_WMMA_RECEIPT_SCHEMA = "tessera.rdna-wmma-arith-receipt.v1"
PROPERTIES = (
    "product_exactness",
    "scale_application_order",
    "accumulation_alignment_width",
    "rounding_mode",
    "subnormal_handling",
    "intermediate_domain",
)
EPSILON = Fraction(1, 1 << 23)
# The cancellation probes retain exponent gaps through 35 and discard gap 36.
# An atom has 64 products and one incoming accumulator. Each alignment loses
# less than one 36-bit quantum. Final normalization returns a 24-bit float.
ALIGNMENT_BITS = 36
ATOM_ERROR = 65 * Fraction(1, 1 << (ALIGNMENT_BITS - 1)) + EPSILON
FP32_MAX = Fraction((1 << 24) - 1) * (1 << 104)

NVIDIA_SM121_MXF4NVF4 = "sm_121.mma.mxf4nvf4.v1"
GFX1201_WMMA_FP8 = "gfx1201.wmma.rne.v1:fp8_fp8"
GFX1201_WMMA_FOLDED_F16 = "gfx1201.wmma.rne.v1:folded_f16"
GFX1201_WMMA_BF16 = "gfx1201.wmma.rne.v1:bf16"
GFX1151_WMMA_FOLDED_F16 = "gfx1151.wmma.ones_complement.v1:folded_f16"
GFX1151_WMMA_F16 = "gfx1151.wmma.ones_complement.v1:f16"
GFX1151_WMMA_BF16 = "gfx1151.wmma.ones_complement.v1:bf16"

RDNA_ARCHES = ("gfx1151", "gfx1201")
RDNA_OPCODE_PREFIX = "v_wmma_f32_16x16x16_"
RDNA_RECEIPT_MODELS = MappingProxyType({
    "gfx1201": "gfx1201.wmma.rne.v1",
    "gfx1151": "gfx1151.wmma.ones_complement.v1",
})
RDNA_RNE_BITS = (0x4b800000, 0x4b800002, 0xcb800000, 0xcb800002)
RDNA_STRIX_TIES = (0x4b800000, 0x4b800002, 0xcb800000, 0xcb800001)
RDNA_BIAS_CASES = ((1, 1, 1), (1, 1, 15), (2, 2, 1), (4, 4, 1), (36, 1, 1), (6, 6, 1))
RDNA_CANCELLATION_EXPONENTS = (-10, -14, -18)
RDNA_TRIPLES = tuple(itertools.permutations(range(16), 3))
# Expected JSON key names in receipt["source_sha256"]; this module never reads those files.
_RDNA_SOURCE_FILES = frozenset(
    f"{stem}.{ext}"
    for stem, ext in (("rdna_wmma", "cuh"), ("rdna_quant", "cuh"), ("test_rdna_wmma_arith", "hip"))
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
GFX_ARCH_RE = re.compile(r"\Agfx[0-9a-f]+\Z")

_RDNA_FOLDED_F16_PROBE_KEYS = frozenset({
    "nan_cases",
    "positive_wmma_exact",
    "signed_conversion_exact",
    "signed_wmma_exact",
    "unsigned_conversion_exact",
    "unsigned_wmma_exact",
})
_RDNA_GFX1151_PROBE_KEYS = frozenset({
    "accumulator_cancel_f32_bits",
    "alignment_f32_bits",
    "cancellation_f32_bits",
    "dot_cancel_f32_bits",
    "dot_cancel_inputs",
    "max_abs_residual",
    "rounding_f32_bits",
    "rounding_mode",
})
_RDNA_GFX1201_PROBE_KEYS = frozenset({
    "accumulator_cancel_f32_bits",
    "alignment_bits",
    "cancellation_a_exact",
    "cancellation_b",
    "dot_cancel_f32_bits",
    "dot_cancel_inputs",
    "k_groups",
    "lost_gaps",
    "retained_gaps",
    "rounding_f32_bits",
    "rounding_mode",
})
_RDNA_FP8_EXTRA_PROBE_KEYS = frozenset({
    "nan_f32_bits",
    "negative_zero_exact",
    "subnormal_controls_exact",
    "subnormal_pairs_exact",
})


class PlatformTokenError(ValueError):
    """A platform token that no build may be keyed on."""


def validate_platform_token(token: object, where: str = "target_platform") -> str:
    if not isinstance(token, str) or not (re.fullmatch(r"sm_[0-9]+", token) or GFX_ARCH_RE.fullmatch(token)):
        raise PlatformTokenError(
            f"{where} must be a platform token -- 'sm_121' or 'gfx1201' -- got {token!r}. "
            "A compute-capability tuple is not a token: gfx1201 and sm_120 both report "
            "(12, 0), so a build keyed on one would be shared by two platforms.")
    return token


def cuda_capability_token(major: int, minor: int) -> str:
    """Return ``sm_<major><minor>`` for a valid single-digit-minor CUDA compute capability."""
    if type(major) is not int or type(minor) is not int or major <= 0 or not 0 <= minor <= 9:
        raise ValueError(
            "CUDA compute_capability must be [major, minor] with major >= 1 and 0 <= minor <= 9, "
            f"got [{major!r}, {minor!r}]"
        )
    return f"sm_{major}{minor}"

# Alignment-truncation recurrence shared with NVIDIA's (64 + 1)*2^-(36 - 1) + 2^-23:
# each sequential K-group sums w products plus the incoming accumulator at b=25 bits,
# losing < 2^-(b-1) per summand before final FP32 RNE normalization (+2^-23).
_GFX1201_FP8_GROUP_ERROR = (8 + 1) * Fraction(1, 1 << (25 - 1)) + EPSILON
_GFX1201_F16_GROUP_ERROR = (4 + 1) * Fraction(1, 1 << (25 - 1)) + EPSILON
_GFX1151_ATOM_ERROR = 2 * EPSILON


class FP4QualificationError(ValueError):
    pass


@dataclass(frozen=True)
class ArithmeticModel:
    """Measured per-instruction accumulation error model for one platform."""
    identity: str
    platform: str
    families: tuple[str, ...]
    instruction: str
    receipt_schema: str
    receipt_model: str
    k_atom: int
    group_width: int
    groups_per_atom: int
    alignment_bits: int | None
    rounding_mode: str
    group_error: Fraction
    atom_error: Fraction
    atom_error_formula: str
    accumulation_bound_formula: str
    probe_kinds: tuple[str, ...] = ()
    compute_capability: tuple[int, int] | None = None


ARITHMETIC_MODELS: Mapping[str, ArithmeticModel] = MappingProxyType({
    NVIDIA_SM121_MXF4NVF4: ArithmeticModel(
        identity=NVIDIA_SM121_MXF4NVF4,
        platform="sm_121",
        families=("TESSERA_E2M1_K2",),
        instruction=INSTRUCTION,
        receipt_schema="tessera.fp4_mma_attestation.v1",
        receipt_model=NVIDIA_SM121_MXF4NVF4,
        k_atom=64,
        group_width=64,
        groups_per_atom=1,
        alignment_bits=ALIGNMENT_BITS,
        rounding_mode="rne",
        group_error=ATOM_ERROR,
        atom_error=ATOM_ERROR,
        atom_error_formula="(65*2^-35+2^-23)*S",
        accumulation_bound_formula="((1+65*2^-35+2^-23)^(K/64)-1)*M",
        compute_capability=(12, 1),
    ),
    GFX1201_WMMA_FP8: ArithmeticModel(
        identity=GFX1201_WMMA_FP8,
        platform="gfx1201",
        families=("TESSERA_E4M3_K1", "TESSERA_E2M1_K2"),
        instruction="v_wmma_f32_16x16x16_fp8_fp8",
        receipt_schema=RDNA_WMMA_RECEIPT_SCHEMA,
        receipt_model="gfx1201.wmma.rne.v1",
        k_atom=16,
        group_width=8,
        groups_per_atom=2,
        alignment_bits=25,
        rounding_mode="rne",
        group_error=_GFX1201_FP8_GROUP_ERROR,
        atom_error=(1 + _GFX1201_FP8_GROUP_ERROR) ** 2 - 1,
        atom_error_formula="((1+9*2^-24+2^-23)^2-1)*S",
        accumulation_bound_formula="((1+9*2^-24+2^-23)^(K/8)-1)*M",
        probe_kinds=("fp8_fp8",),
    ),
    GFX1201_WMMA_FOLDED_F16: ArithmeticModel(
        identity=GFX1201_WMMA_FOLDED_F16,
        platform="gfx1201",
        families=("TESSERA_E2M1_K2",),
        instruction="v_wmma_f32_16x16x16_f16",
        receipt_schema=RDNA_WMMA_RECEIPT_SCHEMA,
        receipt_model="gfx1201.wmma.rne.v1",
        k_atom=16,
        group_width=4,
        groups_per_atom=4,
        alignment_bits=25,
        rounding_mode="rne",
        group_error=_GFX1201_F16_GROUP_ERROR,
        atom_error=(1 + _GFX1201_F16_GROUP_ERROR) ** 4 - 1,
        atom_error_formula="((1+5*2^-24+2^-23)^4-1)*S",
        accumulation_bound_formula="((1+5*2^-24+2^-23)^(K/4)-1)*M",
        probe_kinds=("f16", "folded_f16"),
    ),
    GFX1201_WMMA_BF16: ArithmeticModel(
        identity=GFX1201_WMMA_BF16,
        platform="gfx1201",
        families=("TESSERA_BF16_K1",),
        instruction="v_wmma_f32_16x16x16_bf16",
        receipt_schema=RDNA_WMMA_RECEIPT_SCHEMA,
        receipt_model="gfx1201.wmma.rne.v1",
        k_atom=16,
        group_width=4,
        groups_per_atom=4,
        alignment_bits=25,
        rounding_mode="rne",
        group_error=_GFX1201_F16_GROUP_ERROR,
        atom_error=(1 + _GFX1201_F16_GROUP_ERROR) ** 4 - 1,
        atom_error_formula="((1+5*2^-24+2^-23)^4-1)*S",
        accumulation_bound_formula="((1+5*2^-24+2^-23)^(K/4)-1)*M",
        probe_kinds=("bf16",),
    ),
    GFX1151_WMMA_FOLDED_F16: ArithmeticModel(
        identity=GFX1151_WMMA_FOLDED_F16,
        platform="gfx1151",
        families=("TESSERA_E2M1_K2",),
        instruction="v_wmma_f32_16x16x16_f16",
        receipt_schema=RDNA_WMMA_RECEIPT_SCHEMA,
        receipt_model="gfx1151.wmma.ones_complement.v1",
        k_atom=16,
        group_width=16,
        groups_per_atom=1,
        alignment_bits=None,
        rounding_mode="asymmetric",
        group_error=_GFX1151_ATOM_ERROR,
        atom_error=_GFX1151_ATOM_ERROR,
        atom_error_formula="(2*2^-23)*S",
        accumulation_bound_formula="((1+2*2^-23)^(K/16)-1)*M",
        probe_kinds=("f16", "folded_f16"),
    ),
    GFX1151_WMMA_F16: ArithmeticModel(
        identity=GFX1151_WMMA_F16,
        platform="gfx1151",
        families=("TESSERA_E4M3_K1",),
        instruction="v_wmma_f32_16x16x16_f16",
        receipt_schema=RDNA_WMMA_RECEIPT_SCHEMA,
        receipt_model="gfx1151.wmma.ones_complement.v1",
        k_atom=16,
        group_width=16,
        groups_per_atom=1,
        alignment_bits=None,
        rounding_mode="asymmetric",
        group_error=_GFX1151_ATOM_ERROR,
        atom_error=_GFX1151_ATOM_ERROR,
        atom_error_formula="(2*2^-23)*S",
        accumulation_bound_formula="((1+2*2^-23)^(K/16)-1)*M",
        probe_kinds=("f16",),
    ),
    GFX1151_WMMA_BF16: ArithmeticModel(
        identity=GFX1151_WMMA_BF16,
        platform="gfx1151",
        families=("TESSERA_BF16_K1",),
        instruction="v_wmma_f32_16x16x16_bf16",
        receipt_schema=RDNA_WMMA_RECEIPT_SCHEMA,
        receipt_model="gfx1151.wmma.ones_complement.v1",
        k_atom=16,
        group_width=16,
        groups_per_atom=1,
        alignment_bits=None,
        rounding_mode="asymmetric",
        group_error=_GFX1151_ATOM_ERROR,
        atom_error=_GFX1151_ATOM_ERROR,
        atom_error_formula="(2*2^-23)*S",
        accumulation_bound_formula="((1+2*2^-23)^(K/16)-1)*M",
        probe_kinds=("bf16",),
    ),
})


def require_probe_contract(report, *, device):
    """Refuse a missing or failed required probe by the actual device name."""
    prefix = f"T4 refused on {device}: "
    if not isinstance(report, dict) or report.get("schema") != "tessera.fp4_mma_attestation.v1":
        raise FP4QualificationError(prefix + "native arithmetic evidence is absent")
    if report.get("device", {}).get("device") != device:
        raise FP4QualificationError(prefix + "this device has no measured arithmetic evidence")
    if report.get("instruction") != INSTRUCTION:
        raise FP4QualificationError(prefix + "the required native instruction was not exercised")
    if report.get("harness_status") != "pass":
        raise FP4QualificationError(prefix + "the probe harness did not establish its operand layout")
    results = report.get("properties", {})
    for name in PROPERTIES:
        result = results.get(name, {})
        if result.get("status") != "pass" or type(result.get("cases")) is not int or result["cases"] < 1:
            raise FP4QualificationError(prefix + f"required probe {name} failed or is absent")
    contract = report.get("contract", {})
    if contract.get("alignment_bits_min") != 36 or contract.get("atom_summands") != 65:
        raise FP4QualificationError(prefix + "the accumulation inequality is unsupported")
    if contract.get("scaled_product_error") != "0" or contract.get("atom_error") != "(65*2^-35+2^-23)*S":
        raise FP4QualificationError(prefix + "the product or atom inequality is unsupported")
    return contract


def _f32_bits(value: float) -> int:
    return int.from_bytes(struct.pack("<f", value), "little")


def _quiet_nan_f32(bits) -> bool:
    return type(bits) is int and 0 <= bits < (1 << 32) and (bits & 0x7fc00000) == 0x7fc00000


def _decode_finite_f32_words(words, count: int, where: str) -> list[float]:
    if not isinstance(words, list) or len(words) != count or any(type(b) is not int or not 0 <= b < (1 << 32) for b in words):
        raise FP4QualificationError(f"{where} must carry {count} unsigned 32-bit float words")
    values = [struct.unpack("<f", struct.pack("<I", b))[0] for b in words]
    if not all(map(math.isfinite, values)):
        raise FP4QualificationError(f"{where} contains non-finite float words")
    return values


def _exact_int_list(value, expected) -> bool:
    return (
        isinstance(value, list)
        and len(value) == len(expected)
        and all(type(v) is int and v == e for v, e in zip(value, expected))
    )


def _require_rdna_receipt_field(ok: bool, where: str) -> None:
    if not ok:
        raise FP4QualificationError(f"invalid RDNA arithmetic evidence for {where}")


def get_arithmetic_model(identity: str) -> ArithmeticModel:
    """Return the registered per-instruction error model, or refuse by name."""
    if not isinstance(identity, str) or identity not in ARITHMETIC_MODELS:
        raise FP4QualificationError(
            f"unknown arithmetic identity {identity!r}; known: {sorted(ARITHMETIC_MODELS)}"
        )
    return ARITHMETIC_MODELS[identity]


def arithmetic_models_for(platform: str, family: str | None = None) -> tuple[str, ...]:
    """Return registered arithmetic identities valid for ``platform`` (and ``family`` if given)."""
    return tuple(
        ident for ident, model in ARITHMETIC_MODELS.items()
        if model.platform == platform and (family is None or family in model.families)
    )


@lru_cache(maxsize=4)
def rdna_cancellation_mask(group_width: int) -> tuple[int, str]:
    """Return ``(exact_count, hex_mask)`` for 3,360 RDNA K-group cancellation-B triples."""
    if type(group_width) is not int or group_width not in (4, 8):
        raise ValueError(f"group_width must be 4 or 8 for 16-wide RDNA WMMA, got {group_width!r}")
    mask = sum(
        1 << n
        for n, (i, j, k) in enumerate(RDNA_TRIPLES)
        if k // group_width > max(i, j) // group_width
    )
    return mask.bit_count(), mask.to_bytes(420, "little").hex()


def rdna_cancellation_bias_bits(a: int, b: int, *, accumulator: bool = False) -> int:
    """Return the gfx1151 unnormalized (e_a + e_b) one's-complement cancellation word."""
    if isinstance(a, bool) or isinstance(b, bool) or not (math.isfinite(a) and math.isfinite(b)) or a == 0 or b == 0:
        raise ValueError("cancellation bias requires finite nonzero operand magnitudes")
    exp = math.floor(math.log2(abs(a))) + math.floor(math.log2(abs(b)))
    return _f32_bits(2.0 ** (exp - 23) if accumulator else -(2.0 ** (exp - 24)))


def rdna_expected_kernels(arch: str) -> dict[str, list[str]]:
    """Return the required kernel-to-ISA population for an RDNA WMMA receipt."""
    _require_rdna_receipt_field(arch in RDNA_ARCHES, f"requested scope {arch!r}")
    ops = {
        kind: [RDNA_OPCODE_PREFIX + kind]
        for kind in ("f16", "bf16", *(("fp8_fp8",) if arch == "gfx1201" else ()))
    }
    ops["folded_f16"] = [RDNA_OPCODE_PREFIX + "f16"]
    for dtype in ("bf16", "f16"):
        ops["fp8_" + dtype] = ["load128", "store64"]
        ops["e2m1_" + dtype] = ["load64", "store16"]
    return ops


def rdna_strix_residuals(traces) -> dict[str, float]:
    """Validate gfx1151 cancellation trace words and return per-trace peak residuals."""
    expect = {"a": (0.25, 36), **{str(e): (2.0 ** e, 65536) for e in RDNA_CANCELLATION_EXPONENTS}}
    _require_rdna_receipt_field(isinstance(traces, Mapping) and set(traces) == set(expect), "cancellation traces")
    peaks = {}
    for label, (eps, large) in expect.items():
        vals = _decode_finite_f32_words(traces[label], len(RDNA_TRIPLES), label + " triples")
        peak = max(abs(v - eps) for v in vals)
        _require_rdna_receipt_field(peak <= 2.0 ** -22 * (2 * large + eps), f"{label} cancellation residual {peak}")
        peaks[label] = peak
    return peaks


def validate_rdna_wmma_receipt(
    receipt,
    *,
    arch: str,
    mode: str,
    device: str | None = None,
    expected_source_sha256: Mapping[str, str] | None = None,
) -> None:
    """Single authoritative validator for compile-only and live RDNA WMMA arithmetic receipts."""
    _require_rdna_receipt_field(arch in RDNA_ARCHES and mode in ("compile-only", "live"), "requested scope")
    live = mode == "live"
    base_fields = {
        "schema", "mode", "arch", "compiler", "code_object_sha256",
        "source_sha256", "quant_input_types", "kernels",
    }
    expected_fields = base_fields | ({"device", "probes", "arithmetic_model"} if live else set())
    _require_rdna_receipt_field(isinstance(receipt, Mapping) and set(receipt) == expected_fields, "fields")
    _require_rdna_receipt_field(
        (receipt["schema"], receipt["arch"], receipt["mode"]) == (RDNA_WMMA_RECEIPT_SCHEMA, arch, mode),
        "scope",
    )
    _require_rdna_receipt_field(isinstance(receipt["compiler"], str) and bool(receipt["compiler"].strip()), "compiler")
    _require_rdna_receipt_field(
        isinstance(receipt["code_object_sha256"], str) and bool(_SHA256_RE.fullmatch(receipt["code_object_sha256"])),
        "SHA-256",
    )
    sources = receipt["source_sha256"]
    _require_rdna_receipt_field(
        isinstance(sources, Mapping) and set(sources) == _RDNA_SOURCE_FILES
        and all(isinstance(h, str) and bool(_SHA256_RE.fullmatch(h)) for h in sources.values()),
        "source SHA-256",
    )
    if expected_source_sha256 is not None:
        _require_rdna_receipt_field(
            isinstance(expected_source_sha256, Mapping)
            and set(expected_source_sha256) == _RDNA_SOURCE_FILES
            and all(isinstance(h, str) and bool(_SHA256_RE.fullmatch(h)) for h in expected_source_sha256.values()),
            "expected source SHA-256",
        )
        for name in sorted(_RDNA_SOURCE_FILES):
            if sources[name] != expected_source_sha256[name]:
                raise FP4QualificationError(
                    f"invalid RDNA arithmetic evidence for source SHA-256 drift on {name}: "
                    f"receipt has {sources[name]}, in-tree source has {expected_source_sha256[name]}"
                )
    _require_rdna_receipt_field(
        receipt["quant_input_types"] in (["c10::BFloat16", "c10::Half"], ["hip_bfloat16", "_Float16"]),
        "quant input types",
    )
    expected = rdna_expected_kernels(arch)
    kernels = receipt["kernels"]
    _require_rdna_receipt_field(isinstance(kernels, Mapping) and set(kernels) == set(expected), "kernel population")
    stat_fields = ("vgprs", "sgprs", "private_bytes", "vgpr_spills", "sgpr_spills")
    for name, isa in expected.items():
        row = kernels[name]
        wmma = isa[0].startswith(RDNA_OPCODE_PREFIX)
        order = {"last_wmma_line", "first_exec_write_line"} if wmma else set()
        _require_rdna_receipt_field(
            isinstance(row, Mapping) and set(row) == {"isa", *stat_fields} | order,
            name + " fields",
        )
        _require_rdna_receipt_field(row["isa"] == isa, f"{name} ISA, found {row['isa']}, require {isa}")
        if wmma:
            last, first = row["last_wmma_line"], row["first_exec_write_line"]
            _require_rdna_receipt_field(
                type(last) is int and last > 0 and (first is None or (type(first) is int and first > last)),
                name + " WMMA instruction order",
            )
        for field in stat_fields:
            n = row.get(field)
            _require_rdna_receipt_field(
                type(n) is int and (n > 0 if field in ("vgprs", "sgprs") else n == 0),
                f"{name} {field}={n}",
            )
    if not live:
        return

    dev, probes = receipt["device"], receipt["probes"]
    _require_rdna_receipt_field(
        isinstance(dev, Mapping) and set(dev) == {"arch", "name", "wave_size"}
        and dev.get("arch") == arch and type(dev.get("wave_size")) is int and dev["wave_size"] == 32
        and isinstance(dev.get("name"), str) and bool(dev["name"].strip()),
        "live device",
    )
    if device is not None:
        _require_rdna_receipt_field(dev["name"] == device, f"device name {dev['name']!r} != {device!r}")
    _require_rdna_receipt_field(receipt["arithmetic_model"] == RDNA_RECEIPT_MODELS[arch], "arithmetic model for " + arch)
    native = {k for k, ops in expected.items() if ops[0].startswith(RDNA_OPCODE_PREFIX)}
    _require_rdna_receipt_field(isinstance(probes, Mapping) and set(probes) == native, "probes")

    fold = probes["folded_f16"]
    _require_rdna_receipt_field(
        isinstance(fold, Mapping) and set(fold) == _RDNA_FOLDED_F16_PROBE_KEYS,
        "folded_f16 probe fields",
    )
    _require_rdna_receipt_field(
        type(fold["positive_wmma_exact"]) is int and fold["positive_wmma_exact"] == 1764
        and type(fold["nan_cases"]) is int and fold["nan_cases"] == 32,
        "folded positive products and NaNs",
    )
    for domain, total, floor in (("unsigned", 2032, 882), ("signed", 4064, 1764)):
        conv = fold[domain + "_conversion_exact"]
        wmma = fold[domain + "_wmma_exact"]
        _require_rdna_receipt_field(
            type(conv) is int and conv == total and type(wmma) is int
            and (wmma == total if arch == "gfx1201" else floor <= wmma <= total),
            "folded_f16 " + domain,
        )

    dot_inputs = [list(case) for case in RDNA_BIAS_CASES]
    dot_bits = [rdna_cancellation_bias_bits(a, b) if arch == "gfx1151" else 0 for a, b, _ in RDNA_BIAS_CASES]
    c_bits = [
        rdna_cancellation_bias_bits(a, b, accumulator=True) if arch == "gfx1151" else 0
        for a, b, j in RDNA_BIAS_CASES if j == 1
    ]
    for kind in sorted(native - {"folded_f16"}):
        probe = probes[kind]
        expected_probe_keys = (
            _RDNA_GFX1151_PROBE_KEYS
            if arch == "gfx1151"
            else (_RDNA_GFX1201_PROBE_KEYS | (_RDNA_FP8_EXTRA_PROBE_KEYS if kind == "fp8_fp8" else set()))
        )
        _require_rdna_receipt_field(
            isinstance(probe, Mapping) and set(probe) == expected_probe_keys,
            kind + " probe fields",
        )
        raw_inputs = probe.get("dot_cancel_inputs")
        _require_rdna_receipt_field(
            isinstance(raw_inputs, list) and len(raw_inputs) == len(dot_inputs)
            and all(_exact_int_list(r, exp) for r, exp in zip(raw_inputs, dot_inputs)),
            kind + " dot cancellation inputs",
        )
        _require_rdna_receipt_field(_exact_int_list(probe.get("dot_cancel_f32_bits"), dot_bits), kind + " dot cancellation")
        _require_rdna_receipt_field(_exact_int_list(probe.get("accumulator_cancel_f32_bits"), c_bits), kind + " C cancellation")
        if arch == "gfx1151":
            _decode_finite_f32_words(probe.get("rounding_f32_bits"), 4, kind + " rounding")
            _require_rdna_receipt_field(
                probe.get("rounding_mode") == "asymmetric" and _exact_int_list(probe.get("rounding_f32_bits"), RDNA_STRIX_TIES),
                kind + " asymmetric ties",
            )
            for gap, val in enumerate(_decode_finite_f32_words(probe.get("alignment_f32_bits"), 35, kind + " alignment")):
                eps = 2.0 ** (16 - gap)
                _require_rdna_receipt_field(abs(val - eps) <= 2.0 ** -22 * (2 * 65536 + eps), f"{kind} alignment gap {gap}")
            traces = probe.get("cancellation_f32_bits")
            peaks = rdna_strix_residuals(traces)
            mar = probe.get("max_abs_residual")
            _require_rdna_receipt_field(
                isinstance(mar, Mapping) and set(mar) == set(peaks)
                and all(not isinstance(mar[k], bool) and isinstance(mar[k], (int, float)) and mar[k] == peaks[k] for k in peaks),
                kind + " maximum residual",
            )
            for triple, word in (((0, 1, 2), 0x3e7fff82), ((0, 15, 8), 0x3e7fff80)):
                _require_rdna_receipt_field(traces["a"][RDNA_TRIPLES.index(triple)] == word, f"{kind} cancellation A {triple}")
            continue
        _require_rdna_receipt_field(
            probe.get("rounding_mode") == "rne" and _exact_int_list(probe.get("rounding_f32_bits"), RDNA_RNE_BITS),
            kind + " RNE",
        )
        _require_rdna_receipt_field(
            type(probe.get("alignment_bits")) is int and probe["alignment_bits"] == 25
            and _exact_int_list(probe.get("retained_gaps"), list(range(25)))
            and _exact_int_list(probe.get("lost_gaps"), list(range(25, 35))),
            kind + " alignment",
        )
        width = 8 if kind == "fp8_fp8" else 4
        want_groups = [list(range(i, i + width)) for i in range(0, 16, width)]
        got_groups = probe.get("k_groups")
        _require_rdna_receipt_field(
            isinstance(got_groups, list) and len(got_groups) == len(want_groups)
            and all(_exact_int_list(g, w) for g, w in zip(got_groups, want_groups)),
            kind + " K groups",
        )
        _require_rdna_receipt_field(
            type(probe.get("cancellation_a_exact")) is int and probe["cancellation_a_exact"] == len(RDNA_TRIPLES),
            kind + " cancellation A",
        )
        count, mask_hex = rdna_cancellation_mask(width)
        cb = probe.get("cancellation_b")
        _require_rdna_receipt_field(
            isinstance(cb, Mapping) and set(cb) == {str(e) for e in RDNA_CANCELLATION_EXPONENTS}
            and all(
                isinstance(cb[str(e)], Mapping) and set(cb[str(e)]) == {"exact", "mask"}
                and type(cb[str(e)]["exact"]) is int and cb[str(e)]["exact"] == count
                and type(cb[str(e)]["mask"]) is str and cb[str(e)]["mask"] == mask_hex
                for e in RDNA_CANCELLATION_EXPONENTS
            ),
            kind + " cancellation B",
        )

    if "fp8_fp8" not in native:
        return
    p = probes["fp8_fp8"]
    for field, expected_val in (("subnormal_pairs_exact", 196), ("subnormal_controls_exact", 56), ("negative_zero_exact", 508)):
        val = p.get(field)
        _require_rdna_receipt_field(type(val) is int and val == expected_val, "FP8 subnormals and signed zero")
    nans = p.get("nan_f32_bits")
    _require_rdna_receipt_field(isinstance(nans, list) and len(nans) == 8 and all(map(_quiet_nan_f32, nans)), "FP8 quiet NaNs")


def _validate_sm121_silicon_receipt(receipt, model: ArithmeticModel, device: str | None) -> ArithmeticModel:
    if not isinstance(receipt, Mapping):
        raise FP4QualificationError(f"{model.identity}: silicon receipt must be a mapping")
    dev = receipt.get("device")
    if not isinstance(dev, Mapping):
        raise FP4QualificationError(f"{model.identity}: silicon receipt must carry a device object")
    expected_cap = list(model.compute_capability or ())
    if not _exact_int_list(dev.get("compute_capability"), expected_cap):
        raise FP4QualificationError(
            f"{model.identity}: silicon receipt device.compute_capability must be {expected_cap!r}, "
            f"got {dev.get('compute_capability')!r}"
        )
    for field in ("driver", "runtime"):
        val = dev.get(field)
        if type(val) is not int or val <= 0:
            raise FP4QualificationError(
                f"{model.identity}: silicon receipt device.{field} must be a positive CUDA version integer"
            )
    dev_name = dev.get("device")
    if not isinstance(dev_name, str) or not dev_name.strip():
        raise FP4QualificationError(f"{model.identity}: silicon receipt must name a non-empty device")
    if device is not None and (not isinstance(device, str) or not device.strip()):
        raise FP4QualificationError(f"{model.identity}: requested device must be a non-empty string")
    target = device if device is not None else dev_name
    require_probe_contract(receipt, device=target)
    return model


def require_silicon_arithmetic_receipt(
    receipt,
    *,
    identity: str,
    device: str | None = None,
    expected_source_sha256: Mapping[str, str] | None = None,
) -> ArithmeticModel:
    """Validate an empirical silicon arithmetic receipt against the named model."""
    model = get_arithmetic_model(identity)
    if model.receipt_schema == "tessera.fp4_mma_attestation.v1":
        return _validate_sm121_silicon_receipt(receipt, model, device)
    validate_rdna_wmma_receipt(
        receipt,
        arch=model.platform,
        mode="live",
        device=device,
        expected_source_sha256=expected_source_sha256,
    )
    _require_rdna_receipt_field(receipt["arithmetic_model"] == model.receipt_model, f"{model.identity} arithmetic_model")
    for kind in model.probe_kinds:
        _require_rdna_receipt_field(receipt["kernels"][kind]["isa"] == [model.instruction], f"{model.identity} {kind} ISA")
    return model
