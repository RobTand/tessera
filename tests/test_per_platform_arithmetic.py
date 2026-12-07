"""Per-platform arithmetic error models and serving contract gating (#1841)."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import pytest

from tessera.fp4_arithmetic import (
    ALIGNMENT_BITS,
    ARITHMETIC_MODELS,
    ATOM_ERROR,
    EPSILON,
    FP4QualificationError,
    GFX1151_WMMA_BF16,
    GFX1151_WMMA_F16,
    GFX1151_WMMA_FOLDED_F16,
    GFX1201_WMMA_BF16,
    GFX1201_WMMA_FOLDED_F16,
    GFX1201_WMMA_FP8,
    INSTRUCTION,
    NVIDIA_SM121_MXF4NVF4,
    RDNA_BIAS_CASES,
    RDNA_RNE_BITS,
    RDNA_STRIX_TIES,
    RDNA_WMMA_RECEIPT_SCHEMA,
    arithmetic_models_for,
    derive_model_bound,
    get_arithmetic_model,
    rdna_cancellation_bias_bits,
    rdna_cancellation_mask,
    require_silicon_arithmetic_receipt,
)
from tessera.serving import contract as contract_module

from fp4_arithmetic_attestation_support import fixture_report

ROOT = Path(__file__).resolve().parents[1]
RDNA_ARITH_DRIVER = ROOT / "tests/csrc/check_rdna_wmma_arith.py"
RDNA_BOUNDS_HEADER = ROOT / "tests/csrc/rdna_wmma_bounds.h"


def _in_tree_rdna_source_sha256() -> dict[str, str]:
    from csrc import check_rdna_wmma_arith

    return check_rdna_wmma_arith.source_sha256()


def _sm121_live_receipt() -> dict:
    """Independent in-memory sm_121 silicon receipt matching fp4_arithmetic_probe.cu."""
    report = copy.deepcopy(fixture_report())
    report["device"] = {
        "device": "NVIDIA GB10",
        "compute_capability": [12, 1],
        "driver": 13000,
        "runtime": 13000,
        "cases": 1,
    }
    return report


def _rdna_live_receipt(arch: str) -> dict:
    """Independent in-memory silicon receipt matching the pinned celestia/void probes."""
    kinds = ["f16", "bf16"] + (["fp8_fp8"] if arch == "gfx1201" else [])
    kernels = {}
    for kind in [*kinds, "folded_f16"]:
        op = "v_wmma_f32_16x16x16_" + kind.removeprefix("folded_")
        kernels[kind] = dict(
            vgprs=12, sgprs=16, private_bytes=0, sgpr_spills=0, vgpr_spills=0,
            last_wmma_line=4, first_exec_write_line=5, isa=[op],
        )
    for dtype in ("bf16", "f16"):
        for quant, isa in (("fp8", ["load128", "store64"]), ("e2m1", ["load64", "store16"])):
            kernels[f"{quant}_{dtype}"] = dict(
                vgprs=48, sgprs=24, private_bytes=0, sgpr_spills=0, vgpr_spills=0, isa=isa,
            )
    dot_inputs = [list(case) for case in RDNA_BIAS_CASES]
    probes: dict = {}
    if arch == "gfx1201":
        for kind in kinds:
            width = 8 if kind == "fp8_fp8" else 4
            count, mask_hex = rdna_cancellation_mask(width)
            probes[kind] = dict(
                rounding_mode="rne",
                rounding_f32_bits=list(RDNA_RNE_BITS),
                alignment_bits=25,
                retained_gaps=list(range(25)),
                lost_gaps=list(range(25, 35)),
                k_groups=[list(range(i, i + width)) for i in range(0, 16, width)],
                cancellation_a_exact=3360,
                cancellation_b={str(p): dict(exact=count, mask=mask_hex) for p in (-10, -14, -18)},
                dot_cancel_inputs=copy.deepcopy(dot_inputs),
                dot_cancel_f32_bits=[0] * 6,
                accumulator_cancel_f32_bits=[0] * 5,
            )
        probes["fp8_fp8"].update(
            subnormal_pairs_exact=196,
            subnormal_controls_exact=56,
            negative_zero_exact=508,
            nan_f32_bits=[0xffc00a3d] * 8,
        )
    else:
        triples = tuple(itertools.permutations(range(16), 3))
        idx_0_15_8 = triples.index((0, 15, 8))
        traces = {"a": [0x3e7fff82] * 3360, **{str(e): [0] * 3360 for e in (-10, -14, -18)}}
        traces["a"][idx_0_15_8] = 0x3e7fff80
        align_words = [int.from_bytes(struct.pack("<f", 2.0 ** (16 - i)), "little") for i in range(35)]
        dot_bits = [rdna_cancellation_bias_bits(a, b) for a, b, _ in RDNA_BIAS_CASES]
        acc_bits = [rdna_cancellation_bias_bits(a, b, accumulator=True) for a, b, j in RDNA_BIAS_CASES if j == 1]
        for kind in kinds:
            probes[kind] = dict(
                rounding_mode="asymmetric",
                rounding_f32_bits=list(RDNA_STRIX_TIES),
                dot_cancel_inputs=copy.deepcopy(dot_inputs),
                dot_cancel_f32_bits=list(dot_bits),
                accumulator_cancel_f32_bits=list(acc_bits),
                alignment_f32_bits=list(align_words),
                cancellation_f32_bits=copy.deepcopy(traces),
                max_abs_residual={"a": 2.0 ** -19, **{str(e): 2.0 ** e for e in (-10, -14, -18)}},
            )
    probes["folded_f16"] = dict(
        unsigned_conversion_exact=2032,
        signed_conversion_exact=4064,
        unsigned_wmma_exact=2032,
        signed_wmma_exact=4064,
        positive_wmma_exact=1764,
        nan_cases=32,
    )
    return dict(
        schema=RDNA_WMMA_RECEIPT_SCHEMA,
        arch=arch,
        mode="live",
        compiler="AMD clang version 21.1.8" if arch == "gfx1201" else "AMD clang version 23.0.0git",
        source_sha256=_in_tree_rdna_source_sha256(),
        code_object_sha256="f2" * 32 if arch == "gfx1201" else "a5" * 32,
        quant_input_types=["c10::BFloat16", "c10::Half"],
        kernels=kernels,
        arithmetic_model="gfx1201.wmma.rne.v1" if arch == "gfx1201" else "gfx1151.wmma.ones_complement.v1",
        device=dict(arch=arch, name="AMD Radeon RX 9070 XT" if arch == "gfx1201" else "AMD Radeon 8060S", wave_size=32),
        probes=probes,
    )


def _mint_rdna_a4_contract(
    tmp_path: Path,
    monkeypatch,
    *,
    arch: str,
    identity: str,
    receipt_payload: dict | None = None,
    t2_only: bool = False,
):
    """Build a self-contained serving contract with a synthetic RDNA A4 cell and receipts."""
    payload = copy.deepcopy(contract_module.load_serving_contract())
    # Packaged arithmetic cells cite receipts this temporary tree does not hold.
    payload["lane_eligibility"]["cells"] = [
        c for c in payload["lane_eligibility"]["cells"] if "arithmetic" not in c["evidence"]]
    for key, entry in payload["lane_eligibility"]["platforms"].items():
        if not any(c["platform"] == key for c in payload["lane_eligibility"]["cells"]):
            entry["serve_image"] = None
    platform = payload["lane_eligibility"]["platforms"][arch]
    image = f"example.invalid/rocm-{arch}@sha256:" + ("7" if arch == "gfx1201" else "8") * 64
    activation = "e2m1_group16_ue4m3_dynamic_t2" if t2_only else "e2m1_group16_ue4m3_static"
    platform["serve_image"] = image
    platform["executes"]["TESSERA_E2M1_K2"] = None if t2_only else activation
    platform["activation_contracts"]["TESSERA_E2M1_K2"] = [activation]
    platform["arithmetic_identities"]["TESSERA_E2M1_K2"] = [identity]
    for entry in payload["activation_quantizers"]["platforms"].get(arch, ()):
        if entry["generated"]["image"] is None:
            entry["generated"]["image"] = image
            entry["generated"]["vllm"] = "0.30.0+rocm"

    sr_rel = f"docs/measurements/numerics/{arch}_wmma_arith.json"
    sr_path = tmp_path / sr_rel
    sr_path.parent.mkdir(parents=True, exist_ok=True)
    sr_data = _rdna_live_receipt(arch) if receipt_payload is None else receipt_payload
    sr_path.write_text(json.dumps(sr_data), encoding="utf-8")
    sr_sha = hashlib.sha256(sr_path.read_bytes()).hexdigest()

    rule_path = tmp_path / "pass-rule.md"
    rule_path.write_text("Fixture pass rule.\n", encoding="utf-8")
    cell_id = f"tessera_e2m1_k2_dense_{arch}_decode_resident" + (f"_{activation}" if t2_only else "")
    pair = (f"tessera.rdna_regdirect_a4.dense", f"rdna_regdirect_a4_{arch}")
    summary_records = [
        dict(
            cell=cell_id,
            symbol=pair[0],
            decoder=pair[1],
            cut=cut,
            rungs_pass=[896],
            rungs_withdrawn=[],
            verdict="PASS",
            measured=[dict(rung=896, rows=1, cols=128, k_split=1, last_tile_partial=False, superblock_width=None)],
        )
        for cut in ("TP1", "TP2/rank0", "TP2/rank1")
    ]
    summary_rel = f"docs/measurements/numerics/{arch}_a4_summary.json"
    summary_path = tmp_path / summary_rel
    summary_data = dict(
        schema="tessera.numerics_summary.v1",
        rule_sha256=hashlib.sha256(rule_path.read_bytes()).hexdigest(),
        receipt_sha256="d" * 64,
        tool=dict(commit="e" * 40, tree_sha256="f" * 64),
        image_digest=image,
        records=summary_records,
    )
    summary_path.write_text(json.dumps(summary_data), encoding="utf-8")
    summary_sha = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    cell = dict(
        id=cell_id,
        platform=arch,
        family="TESSERA_E2M1_K2",
        structure="dense",
        regime="decode",
        rungs_q256=[896],
        run_tables=[[7]],
        activation_contract=activation,
        arithmetic_identity=identity,
        executes=[dict(symbol=pair[0], decoder=pair[1], rungs_q256=[896])],
        route_status="backed_with_serve_flag",
        qualification="device_qualified",
        requires_plugin="tessera",
        requires_serve_flags=["TESSERA_SERVE_MODE=resident"],
        predicates=[],
        runtime=dict(
            image=image,
            kernel_build=f"rocm-{arch}-test-build",
            execution_modes=["eager"],
            vllm="0.30.0+rocm",
            torch="2.12.1+rocm7.1",
        ),
        evidence=dict(
            grade="route_only",
            kl=[],
            artifact=None,
            smoke=dict(status="not_recorded", receipt=None, attribution="unattributed", control=None, record=None),
            arithmetic=dict(
                receipt=summary_rel,
                sha256=summary_sha,
                scope=contract_module.ARITHMETIC_SCOPE,
                silicon_receipt=dict(
                    schema=RDNA_WMMA_RECEIPT_SCHEMA,
                    arithmetic_identity=identity,
                    receipt=sr_rel,
                    sha256=sr_sha,
                ),
            ),
        ),
    )
    scoped = dict(
        platform=arch,
        family="TESSERA_E2M1_K2",
        structure="dense",
        regimes=("decode",),
        residencies=("resident",),
        image=image,
        kernel_build=cell["runtime"]["kernel_build"],
        execution_modes=("eager",),
        activation_contract=activation,
        rungs_q256=(896,),
        pair=pair,
        receipt="experiments/results/fixture_rdna_a4_census.json",
    )
    monkeypatch.setattr(contract_module, "_SCOPED_EXECUTION_RECEIPTS",
                        (*contract_module._SCOPED_EXECUTION_RECEIPTS, scoped))
    payload["lane_eligibility"]["cells"].append(cell)
    return payload, cell, rule_path, summary_path, sr_path


def test_arithmetic_model_registry_and_exact_formulas():
    sm121 = get_arithmetic_model(NVIDIA_SM121_MXF4NVF4)
    assert sm121.platform == "sm_121"
    assert sm121.instruction == INSTRUCTION
    assert sm121.k_atom == 64 and sm121.alignment_bits == ALIGNMENT_BITS == 36
    assert sm121.atom_error == ATOM_ERROR == 65 * Fraction(1, 1 << 35) + EPSILON

    g12_fp8 = get_arithmetic_model(GFX1201_WMMA_FP8)
    assert g12_fp8.platform == "gfx1201" and g12_fp8.k_atom == 16
    assert (g12_fp8.group_width, g12_fp8.groups_per_atom, g12_fp8.alignment_bits) == (8, 2, 25)
    assert g12_fp8.group_error == 9 * Fraction(1, 1 << 24) + EPSILON
    assert g12_fp8.atom_error == (1 + g12_fp8.group_error) ** 2 - 1

    g12_f16 = get_arithmetic_model(GFX1201_WMMA_FOLDED_F16)
    assert g12_f16.platform == "gfx1201" and g12_f16.k_atom == 16
    assert (g12_f16.group_width, g12_f16.groups_per_atom, g12_f16.alignment_bits) == (4, 4, 25)
    assert g12_f16.group_error == 5 * Fraction(1, 1 << 24) + EPSILON
    assert g12_f16.atom_error == (1 + g12_f16.group_error) ** 4 - 1

    g11_f16 = get_arithmetic_model(GFX1151_WMMA_FOLDED_F16)
    assert g11_f16.platform == "gfx1151" and g11_f16.k_atom == 16
    assert g11_f16.alignment_bits is None and g11_f16.rounding_mode == "asymmetric"
    assert g11_f16.atom_error == 2 * EPSILON == Fraction(1, 1 << 22)

    # Every registered model's atom_error matches its group recurrence, and every
    # alignment-measured model derives group_error = (w + 1) * 2^-(b - 1) + 2^-23.
    for model in ARITHMETIC_MODELS.values():
        assert model.atom_error == (1 + model.group_error) ** model.groups_per_atom - 1
        if model.alignment_bits is not None:
            expected_group = (model.group_width + 1) * Fraction(1, 1 << (model.alignment_bits - 1)) + EPSILON
            assert model.group_error == expected_group

    assert arithmetic_models_for("sm_121", "TESSERA_E2M1_K2") == (NVIDIA_SM121_MXF4NVF4,)
    assert set(arithmetic_models_for("gfx1201", "TESSERA_E2M1_K2")) == {GFX1201_WMMA_FP8, GFX1201_WMMA_FOLDED_F16}
    assert arithmetic_models_for("gfx1151", "TESSERA_E2M1_K2") == (GFX1151_WMMA_FOLDED_F16,)
    assert arithmetic_models_for("gfx1201", "TESSERA_BF16_K1") == (GFX1201_WMMA_BF16,)
    assert arithmetic_models_for("gfx1151", "TESSERA_BF16_K1") == (GFX1151_WMMA_BF16,)
    assert arithmetic_models_for("gfx1151", "TESSERA_E4M3_K1") == (GFX1151_WMMA_F16,)

    with pytest.raises(FP4QualificationError, match="unknown arithmetic identity"):
        get_arithmetic_model("amd.generic.v1")


def test_rdna_cancellation_probe_helpers_match_dual_silicon_measurements():
    count_fp8, mask_fp8 = rdna_cancellation_mask(8)
    count_f16, mask_f16 = rdna_cancellation_mask(4)
    assert count_fp8 == 448 and len(bytes.fromhex(mask_fp8)) == 420
    assert count_f16 == 800 and len(bytes.fromhex(mask_f16)) == 420
    # Unnormalized operand-exponent-sum (e_a + e_b) one's-complement bias on gfx1151:
    # 36 * 1 -> e_a + e_b = 5 -> -2^-19 (0xb6000000); 6 * 6 -> e_a + e_b = 4 -> -2^-20 (0xb5800000).
    assert rdna_cancellation_bias_bits(36, 1) == 0xb6000000
    assert rdna_cancellation_bias_bits(6, 6) == 0xb5800000
    assert rdna_cancellation_bias_bits(36, 1, accumulator=True) == 0x36800000
    assert rdna_cancellation_bias_bits(6, 6, accumulator=True) == 0x36000000
    assert rdna_cancellation_bias_bits(1, 1) == 0xb3800000
    assert rdna_cancellation_bias_bits(1, 1, accumulator=True) == 0x34000000


def test_silicon_receipt_verification_and_mutation_refusals():
    # Positive controls across all three silicon platforms.
    sm121 = _sm121_live_receipt()
    assert require_silicon_arithmetic_receipt(sm121, identity=NVIDIA_SM121_MXF4NVF4).platform == "sm_121"
    assert require_silicon_arithmetic_receipt(sm121, identity=NVIDIA_SM121_MXF4NVF4, device="NVIDIA GB10").platform == "sm_121"
    g12 = _rdna_live_receipt("gfx1201")
    for ident in (GFX1201_WMMA_FP8, GFX1201_WMMA_FOLDED_F16, GFX1201_WMMA_BF16):
        assert require_silicon_arithmetic_receipt(g12, identity=ident).identity == ident
    g11 = _rdna_live_receipt("gfx1151")
    for ident in (GFX1151_WMMA_FOLDED_F16, GFX1151_WMMA_F16, GFX1151_WMMA_BF16):
        assert require_silicon_arithmetic_receipt(g11, identity=ident).identity == ident

    # sm_121 gate must refuse CPU fixtures, wrong compute capabilities, missing driver/runtime,
    # and device-name mismatches rather than self-attesting device.device.
    with pytest.raises(FP4QualificationError, match="compute_capability"):
        require_silicon_arithmetic_receipt(fixture_report(), identity=NVIDIA_SM121_MXF4NVF4)
    with pytest.raises(FP4QualificationError, match="compute_capability"):
        require_silicon_arithmetic_receipt(fixture_report(), identity=NVIDIA_SM121_MXF4NVF4, device="CPU test fixture")
    for bad_device in (
        {"device": "NVIDIA H100 80GB HBM3"},
        {"device": "NVIDIA H100 80GB HBM3", "compute_capability": [9, 0], "driver": 13000, "runtime": 13000},
        {"device": "NVIDIA GB10", "compute_capability": [True, True], "driver": 13000, "runtime": 13000},
        {"device": "NVIDIA GB10", "compute_capability": [12, 1], "driver": 0, "runtime": 13000},
        {"device": "NVIDIA GB10", "compute_capability": [12, 1], "driver": True, "runtime": 13000},
    ):
        with pytest.raises(FP4QualificationError):
            require_silicon_arithmetic_receipt({**sm121, "device": bad_device}, identity=NVIDIA_SM121_MXF4NVF4)
    with pytest.raises(FP4QualificationError, match="measured arithmetic evidence"):
        require_silicon_arithmetic_receipt(sm121, identity=NVIDIA_SM121_MXF4NVF4, device="NVIDIA H100 80GB HBM3")

    # Cross-platform, compile-only, partial-population, and unknown-field RDNA refusals.
    with pytest.raises(FP4QualificationError):
        require_silicon_arithmetic_receipt(g12, identity=GFX1151_WMMA_FOLDED_F16)
    with pytest.raises(FP4QualificationError):
        require_silicon_arithmetic_receipt(g11, identity=GFX1201_WMMA_FOLDED_F16)
    with pytest.raises(FP4QualificationError):
        require_silicon_arithmetic_receipt({**g12, "mode": "compile-only"}, identity=GFX1201_WMMA_FP8)
    with pytest.raises(FP4QualificationError, match="fields"):
        require_silicon_arithmetic_receipt({**g12, "forged_extra": 1}, identity=GFX1201_WMMA_FP8)
    partial_g12 = copy.deepcopy(g12)
    partial_g12["kernels"] = {"fp8_fp8": partial_g12["kernels"]["fp8_fp8"]}
    partial_g12["probes"] = {"fp8_fp8": partial_g12["probes"]["fp8_fp8"]}
    with pytest.raises(FP4QualificationError, match="kernel population"):
        require_silicon_arithmetic_receipt(partial_g12, identity=GFX1201_WMMA_FP8)
    extra_kernel_field = copy.deepcopy(g12)
    extra_kernel_field["kernels"]["fp8_fp8"]["executed"] = True
    with pytest.raises(FP4QualificationError, match="fields"):
        require_silicon_arithmetic_receipt(extra_kernel_field, identity=GFX1201_WMMA_FP8)
    bool_wave = copy.deepcopy(g12)
    bool_wave["device"]["wave_size"] = True
    with pytest.raises(FP4QualificationError):
        require_silicon_arithmetic_receipt(bool_wave, identity=GFX1201_WMMA_FP8)

    # Probe mutations on gfx1201 must refuse.
    for ident, path, bad in (
        (GFX1201_WMMA_FP8, ("probes", "fp8_fp8", "alignment_bits"), 24),
        (GFX1201_WMMA_FP8, ("probes", "fp8_fp8", "subnormal_pairs_exact"), 195),
        (GFX1201_WMMA_FP8, ("probes", "fp8_fp8", "k_groups"), [list(range(16))]),
        (GFX1201_WMMA_FP8, ("probes", "fp8_fp8", "cancellation_b", "-10", "exact"), 447),
        (GFX1201_WMMA_FOLDED_F16, ("probes", "folded_f16", "signed_wmma_exact"), 4063),
        (GFX1201_WMMA_FOLDED_F16, ("probes", "f16", "cancellation_a_exact"), 3359),
        (GFX1201_WMMA_FOLDED_F16, ("kernels", "f16", "vgpr_spills"), 1),
        (GFX1201_WMMA_FOLDED_F16, ("kernels", "f16", "first_exec_write_line"), 3),
    ):
        broken = copy.deepcopy(g12)
        node = broken
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = bad
        with pytest.raises(FP4QualificationError):
            require_silicon_arithmetic_receipt(broken, identity=ident)

    # Probe mutations on gfx1151 (pinned void receipt) must refuse.
    for path, bad in (
        (("probes", "f16", "rounding_f32_bits"), list(RDNA_RNE_BITS)),
        (("probes", "f16", "dot_cancel_f32_bits", 5), 0xb6000000),
        (("probes", "f16", "accumulator_cancel_f32_bits", 4), 0x36800000),
        (("probes", "f16", "cancellation_f32_bits", "a", 0), 0x3e7fff80),
        (("probes", "f16", "max_abs_residual", "a"), 0.0),
        (("probes", "folded_f16", "positive_wmma_exact"), 1763),
    ):
        broken = copy.deepcopy(g11)
        node = broken
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = bad
        with pytest.raises(FP4QualificationError):
            require_silicon_arithmetic_receipt(broken, identity=GFX1151_WMMA_FOLDED_F16)


def test_derive_model_bound_per_instruction_and_cancellation_envelopes():
    m_val = Fraction(123, 8)
    sm121 = derive_model_bound(m_val, k=128, identity=NVIDIA_SM121_MXF4NVF4, receipt=_sm121_live_receipt())
    assert sm121["arithmetic_identity"] == NVIDIA_SM121_MXF4NVF4
    assert Fraction(sm121["exact_bound"]) == ((1 + ATOM_ERROR) ** 2 - 1) * m_val
    with pytest.raises(FP4QualificationError, match="compute_capability"):
        derive_model_bound(m_val, k=128, identity=NVIDIA_SM121_MXF4NVF4, receipt=fixture_report())

    g12 = _rdna_live_receipt("gfx1201")
    for ident in (GFX1201_WMMA_FP8, GFX1201_WMMA_FOLDED_F16):
        model = get_arithmetic_model(ident)
        res = derive_model_bound(m_val, k=64, identity=ident, receipt=g12)
        expected = ((1 + model.atom_error) ** 4 - 1) * m_val
        assert res["atoms"] == 4 and Fraction(res["exact_bound"]) == expected
        assert Fraction(res["absolute_bound"]) >= expected
        assert res["boundary_term"] == "0"
        # Gap-25 cancellation worst case (peak=65536, eps=2^-9, M=131072+2^-9) must stay inside 1-atom bound.
        cancel = derive_model_bound(Fraction(131072) + Fraction(1, 512), k=16, identity=ident, receipt=g12)
        assert Fraction(cancel["exact_bound"]) >= Fraction(1, 512)

    g11 = _rdna_live_receipt("gfx1151")
    res11 = derive_model_bound(m_val, k=64, identity=GFX1151_WMMA_FOLDED_F16, receipt=g11)
    base11 = ((1 + Fraction(1, 1 << 22)) ** 4 - 1) * m_val
    assert res11["atoms"] == 4 and Fraction(res11["exact_bound"]) == base11
    assert res11["boundary_term"] == "0"
    # Pinned void cancellation A residual (2^-19 on +-36 + 0.25, M=72.25) is strictly bounded.
    cancel11 = derive_model_bound(Fraction(289, 4), k=16, identity=GFX1151_WMMA_FOLDED_F16, receipt=g11)
    assert Fraction(cancel11["exact_bound"]) >= Fraction(1, 1 << 19)

    # RDNA silicon receipts carry no float32_multiply or bfloat16_conversion boundary probes;
    # applying unattested output boundaries must refuse closed (AGENTS.md Rule 6).
    for ident, rcpt in (
        (GFX1201_WMMA_FP8, g12),
        (GFX1201_WMMA_FOLDED_F16, g12),
        (GFX1151_WMMA_FOLDED_F16, g11),
    ):
        with pytest.raises(FP4QualificationError, match="float32_multiply"):
            derive_model_bound(m_val, k=64, identity=ident, receipt=rcpt, output_scale=2)
        with pytest.raises(FP4QualificationError, match="output-conversion"):
            derive_model_bound(m_val, k=64, identity=ident, receipt=rcpt, output_dtype="bfloat16")
        with pytest.raises(FP4QualificationError, match="output-conversion"):
            derive_model_bound(m_val, k=64, identity=ident, receipt=rcpt, output_dtype="float16")

    with pytest.raises(FP4QualificationError, match="16-column atom"):
        derive_model_bound(1, k=24, identity=GFX1201_WMMA_FOLDED_F16, receipt=g12)


def test_serving_contract_v78_platform_arithmetic_identities():
    packaged = contract_module.load_serving_contract()
    assert packaged["contract_version"] >= 78
    # sm_121 cells predate per-platform identities; every other cell must name one (v82, #2422).
    for c in packaged["lane_eligibility"]["cells"]:
        assert (contract_module.cell_arithmetic_identity(c) is None) == (c["platform"] == "sm_121"), c["id"]
    assert contract_module.platform_arithmetic_identities("TESSERA_E2M1_K2", "sm_121", packaged) == (
        NVIDIA_SM121_MXF4NVF4,
    )
    assert contract_module.platform_arithmetic_identities("TESSERA_BF16_K1", "gfx1201", packaged) == (
        GFX1201_WMMA_BF16,
    )
    assert contract_module.platform_arithmetic_identities("TESSERA_BF16_K1", "gfx1151", packaged) == (
        GFX1151_WMMA_BF16,
    )
    assert contract_module.platform_arithmetic_identities("TESSERA_E2M1_K2", "gfx1201", packaged) == (
        GFX1201_WMMA_FOLDED_F16,
    )
    assert contract_module.platform_arithmetic_identities("TESSERA_E2M1_K2", "gfx1151", packaged) == ()
    assert contract_module.platform_arithmetic_identities("TESSERA_E2M1_K2", "sm_90", packaged) == ()
    with pytest.raises(KeyError):
        contract_module.platform_arithmetic_identities("UNKNOWN_FAMILY", "gfx1201", packaged)

    # Reject unknown, cross-platform, cross-family, duplicate, and unbacked arithmetic identities.
    for platform, family, value, match in (
        ("gfx1201", "TESSERA_BF16_K1", ["amd_unknown_v1"], "arithmetic_identities"),
        ("gfx1151", "TESSERA_BF16_K1", [GFX1201_WMMA_BF16], "arithmetic_identities"),
        ("gfx1201", "TESSERA_BF16_K1", [GFX1201_WMMA_FOLDED_F16], "arithmetic_identities"),
        ("gfx1201", "TESSERA_BF16_K1", [GFX1201_WMMA_BF16, GFX1201_WMMA_BF16], "arithmetic_identities"),
        ("gfx1151", "TESSERA_E2M1_K2", [GFX1151_WMMA_FOLDED_F16], "unbacked"),
    ):
        broken = copy.deepcopy(packaged)
        broken["lane_eligibility"]["platforms"][platform]["arithmetic_identities"][family] = value
        with pytest.raises(ValueError, match=match):
            contract_module.validate_serving_contract(broken)

    # Platform key must match its declared device architecture (gcn_arch or compute_capability).
    for platform, field, value, match in (
        ("gfx1201", "gcn_arch", "gfx1151", "gcn_arch"),
        ("sm_121", "compute_capability", [8, 6], "compute_capability"),
        ("sm_121", "compute_capability", [True, True], "compute_capability"),
    ):
        broken = copy.deepcopy(packaged)
        broken["lane_eligibility"]["platforms"][platform][field] = value
        with pytest.raises(ValueError, match=match):
            contract_module.validate_serving_contract(broken)


@pytest.mark.parametrize("arch,identity,t2_only", [
    ("gfx1201", GFX1201_WMMA_FOLDED_F16, False),
    ("gfx1201", GFX1201_WMMA_FP8, True),
    ("gfx1151", GFX1151_WMMA_FOLDED_F16, False),
])
def test_non_sm121_cell_requires_arithmetic_identity_and_silicon_receipt(
    tmp_path, monkeypatch, arch, identity, t2_only
):
    payload, cell, rule_path, summary_path, sr_path = _mint_rdna_a4_contract(
        tmp_path, monkeypatch, arch=arch, identity=identity, t2_only=t2_only
    )
    # Positive control passes both schema validation and tree-level silicon receipt verification
    # (including when the silicon receipt JSON sits in the same numerics/ directory as summaries).
    live_sources = _in_tree_rdna_source_sha256()
    contract_module.validate_serving_contract(payload)
    contract_module.check_arithmetic_receipts(
        payload, tmp_path, rule_path, summaries=[summary_path, sr_path], expected_rdna_source_sha256=live_sources
    )
    assert contract_module.cell_arithmetic_identity(cell) == identity

    # An unreferenced JSON in numerics/ cannot bypass the non-PASS scan by self-declaring a silicon schema.
    orphan_fail = tmp_path / "docs/measurements/numerics/orphan_fail.json"
    orphan_fail.write_text(
        json.dumps({"schema": RDNA_WMMA_RECEIPT_SCHEMA, "records": [{"verdict": "FAIL"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-PASS unit"):
        contract_module.check_arithmetic_receipts(
            payload, tmp_path, rule_path, summaries=[summary_path, sr_path, orphan_fail],
            expected_rdna_source_sha256=live_sources,
        )
    orphan_empty = tmp_path / "docs/measurements/numerics/orphan_empty.json"
    orphan_empty.write_text(json.dumps({"schema": RDNA_WMMA_RECEIPT_SCHEMA}), encoding="utf-8")
    with pytest.raises(ValueError, match="records"):
        contract_module.check_arithmetic_receipts(
            payload, tmp_path, rule_path, summaries=[summary_path, sr_path, orphan_empty],
            expected_rdna_source_sha256=live_sources,
        )

    # Pre-v78 historical documents retain compatibility when non-sm_121 cells lack v78 silicon fields.
    from tessera.serving.ext import native_extensions_for_version
    historical = copy.deepcopy(payload)
    historical["contract_version"] = 77
    historical["native_extensions"] = native_extensions_for_version(77)
    historical.pop("native_libraries")  # first published in v84
    del historical["lane_eligibility"]["cells"][-1]["arithmetic_identity"]
    del historical["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]["silicon_receipt"]
    contract_module.validate_serving_contract(historical)

    # Even compile_only + unbacked non-sm_121 cells cannot bypass the silicon receipt gate.
    compile_only = copy.deepcopy(payload)
    compile_only["lane_eligibility"]["cells"][-1]["qualification"] = "compile_only"
    compile_only["lane_eligibility"]["cells"][-1]["route_status"] = "unbacked"
    del compile_only["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]
    with pytest.raises(ValueError, match="silicon_receipt is required"):
        contract_module.validate_serving_contract(compile_only)

    # Missing cell.arithmetic_identity refuses unconditionally (even require_arithmetic=False).
    no_id = copy.deepcopy(payload)
    del no_id["lane_eligibility"]["cells"][-1]["arithmetic_identity"]
    with pytest.raises(ValueError, match="arithmetic_identity is required"):
        contract_module.validate_serving_contract(no_id)

    # Missing evidence.arithmetic refuses unconditionally on non-sm_121.
    no_arith = copy.deepcopy(payload)
    del no_arith["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]
    with pytest.raises(ValueError, match="silicon_receipt is required"):
        contract_module.validate_serving_contract(no_arith)

    # Missing silicon_receipt inside evidence.arithmetic refuses unconditionally on non-sm_121.
    no_sr = copy.deepcopy(payload)
    del no_sr["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]["silicon_receipt"]
    with pytest.raises(ValueError, match="silicon_receipt is required"):
        contract_module.validate_serving_contract(no_sr)

    # Mismatched silicon_receipt.schema refuses.
    bad_schema = copy.deepcopy(payload)
    bad_schema["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]["silicon_receipt"]["schema"] = "bad.v0"
    with pytest.raises(ValueError, match="schema"):
        contract_module.validate_serving_contract(bad_schema)

    # Mismatched identity between cell and platform refuses.
    no_plat_id = copy.deepcopy(payload)
    no_plat_id["lane_eligibility"]["platforms"][arch]["arithmetic_identities"]["TESSERA_E2M1_K2"] = []
    with pytest.raises(ValueError, match="arithmetic_identities"):
        contract_module.validate_serving_contract(no_plat_id)

    # Tampered silicon receipt digest refuses in check_arithmetic_receipts.
    sr_path.write_text(sr_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="silicon_receipt sha256 differs"):
        contract_module.check_arithmetic_receipts(
            payload, tmp_path, rule_path, summaries=[summary_path], expected_rdna_source_sha256=live_sources
        )

    # Valid digest but mutated silicon probe refuses inside require_silicon_arithmetic_receipt.
    mutated = json.loads(sr_path.read_text(encoding="utf-8"))
    if identity == GFX1201_WMMA_FP8:
        mutated["probes"]["fp8_fp8"]["subnormal_pairs_exact"] = 195
    else:
        mutated["probes"]["folded_f16"]["positive_wmma_exact"] = 1763
    sr_path.write_text(json.dumps(mutated), encoding="utf-8")
    payload["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]["silicon_receipt"]["sha256"] = (
        hashlib.sha256(sr_path.read_bytes()).hexdigest()
    )
    with pytest.raises(FP4QualificationError):
        contract_module.check_arithmetic_receipts(
            payload, tmp_path, rule_path, summaries=[summary_path], expected_rdna_source_sha256=live_sources
        )


def test_rdna_silicon_receipt_binds_to_in_tree_sources(tmp_path, monkeypatch):
    """#2394: RDNA silicon receipts must match current in-tree kernel sources and cannot omit the digest check."""
    payload, _, rule_path, summary_path, sr_path = _mint_rdna_a4_contract(
        tmp_path, monkeypatch, arch="gfx1201", identity=GFX1201_WMMA_FOLDED_F16
    )
    # Omitting expected_rdna_source_sha256 on a contract with an RDNA silicon_receipt must refuse closed.
    with pytest.raises(ValueError, match="expected_rdna_source_sha256"):
        contract_module.check_arithmetic_receipts(payload, tmp_path, rule_path, summaries=[summary_path, sr_path])

    live_sources = _in_tree_rdna_source_sha256()
    assert set(live_sources) == {"rdna_wmma.cuh", "rdna_quant.cuh", "test_rdna_wmma_arith.hip"}
    contract_module.check_arithmetic_receipts(
        payload, tmp_path, rule_path, summaries=[summary_path, sr_path], expected_rdna_source_sha256=live_sources
    )

    # Stale source_sha256 on any of the three kernel/probe files must refuse even with a valid receipt file sha256.
    base_receipt = json.loads(sr_path.read_text(encoding="utf-8"))
    bound = derive_model_bound(
        Fraction(123, 8), k=64, identity=GFX1201_WMMA_FOLDED_F16, receipt=base_receipt,
        expected_source_sha256=live_sources,
    )
    assert bound["atoms"] == 4
    for drifted_file in ("rdna_wmma.cuh", "rdna_quant.cuh", "test_rdna_wmma_arith.hip"):
        stale = copy.deepcopy(base_receipt)
        stale["source_sha256"][drifted_file] = "00" * 32
        with pytest.raises(FP4QualificationError, match=f"source SHA-256 drift.*{re.escape(drifted_file)}"):
            require_silicon_arithmetic_receipt(
                stale, identity=GFX1201_WMMA_FOLDED_F16, expected_source_sha256=live_sources
            )
        with pytest.raises(FP4QualificationError, match=f"source SHA-256 drift.*{re.escape(drifted_file)}"):
            derive_model_bound(
                Fraction(123, 8), k=64, identity=GFX1201_WMMA_FOLDED_F16, receipt=stale,
                expected_source_sha256=live_sources,
            )
        sr_path.write_text(json.dumps(stale), encoding="utf-8")
        payload["lane_eligibility"]["cells"][-1]["evidence"]["arithmetic"]["silicon_receipt"]["sha256"] = (
            hashlib.sha256(sr_path.read_bytes()).hexdigest()
        )
        with pytest.raises(FP4QualificationError, match=f"source SHA-256 drift.*{re.escape(drifted_file)}"):
            contract_module.check_arithmetic_receipts(
                payload, tmp_path, rule_path, summaries=[summary_path, sr_path], expected_rdna_source_sha256=live_sources
            )

    # Malformed caller expected_source_sha256 map must also refuse closed.
    with pytest.raises(FP4QualificationError, match="expected source SHA-256"):
        require_silicon_arithmetic_receipt(
            base_receipt, identity=GFX1201_WMMA_FOLDED_F16, expected_source_sha256={"rdna_wmma.cuh": "00" * 32}
        )


def test_platform_backend_and_capability_binding_refuses_spoofing():
    """#2394: HIP cannot spoof an sm_* key, and CUDA capability minor must be single-digit."""
    packaged = contract_module.load_serving_contract()

    # HIP platform cannot claim gcn_arch="sm_121" to keep NVIDIA identity or v78 exemption.
    spoof_hip = copy.deepcopy(packaged)
    sm121 = spoof_hip["lane_eligibility"]["platforms"]["sm_121"]
    del sm121["compute_capability"]
    sm121["backend"] = "hip"
    sm121["gcn_arch"] = "sm_121"
    with pytest.raises(ValueError, match="gcn_arch"):
        contract_module.validate_serving_contract(spoof_hip)

    # CUDA capability [1, 21] must not spell sm_121.
    ambiguous_cuda = copy.deepcopy(packaged)
    ambiguous_cuda["lane_eligibility"]["platforms"]["sm_121"]["compute_capability"] = [1, 21]
    with pytest.raises(ValueError, match="compute_capability"):
        contract_module.validate_serving_contract(ambiguous_cuda)

    # Zero major capability must also refuse.
    zero_major = copy.deepcopy(packaged)
    zero_major["lane_eligibility"]["platforms"]["sm_00"] = dict(
        copy.deepcopy(zero_major["lane_eligibility"]["platforms"]["gfx1151"]),
        backend="cuda",
        compute_capability=[0, 0],
    )
    del zero_major["lane_eligibility"]["platforms"]["sm_00"]["gcn_arch"]
    zero_major["lane_eligibility"]["platforms"]["sm_00"].pop("arithmetic_identities", None)
    with pytest.raises(ValueError, match="compute_capability"):
        contract_module.validate_serving_contract(zero_major)


def test_rdna_probe_subobjects_refuse_unexpected_extra_keys():
    """#2394: RDNA probe sub-objects enforce exact field sets on both gfx1201 and gfx1151."""
    g12 = _rdna_live_receipt("gfx1201")
    for kind, ident in (
        ("folded_f16", GFX1201_WMMA_FOLDED_F16),
        ("f16", GFX1201_WMMA_FOLDED_F16),
        ("bf16", GFX1201_WMMA_BF16),
        ("fp8_fp8", GFX1201_WMMA_FP8),
    ):
        forged = copy.deepcopy(g12)
        forged["probes"][kind]["forged_extra"] = 1
        with pytest.raises(FP4QualificationError, match="probe fields"):
            require_silicon_arithmetic_receipt(forged, identity=ident)

    g11 = _rdna_live_receipt("gfx1151")
    for kind, ident in (
        ("folded_f16", GFX1151_WMMA_FOLDED_F16),
        ("f16", GFX1151_WMMA_F16),
        ("bf16", GFX1151_WMMA_BF16),
    ):
        forged = copy.deepcopy(g11)
        forged["probes"][kind]["forged_extra"] = 1
        with pytest.raises(FP4QualificationError, match="probe fields"):
            require_silicon_arithmetic_receipt(forged, identity=ident)


def test_unreferenced_summary_without_records_refuses_with_value_error(tmp_path):
    """#2394: missing 'records' in an unreferenced numerics JSON raises a named ValueError, not bare KeyError."""
    packaged = contract_module.load_serving_contract()
    rule_path = tmp_path / "pass-rule.md"
    rule_path.write_text("Fixture pass rule.\n", encoding="utf-8")
    orphan = tmp_path / "orphan_no_records.json"
    orphan.write_text(json.dumps({"schema": RDNA_WMMA_RECEIPT_SCHEMA}), encoding="utf-8")
    with pytest.raises(ValueError, match="records"):
        contract_module.check_arithmetic_receipts(packaged, tmp_path, rule_path, summaries=[orphan])


def test_gfx1151_atom_error_matches_c_oracle_header():
    """#2394: Python gfx1151 atom_error matches rdna_wmma_bounds.h's C++ constant."""
    header = RDNA_BOUNDS_HEADER.read_text(encoding="utf-8")
    match = re.search(
        r"constexpr\s+double\s+atom_error\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*\*\s*std::numeric_limits<float>::epsilon\(\);",
        header,
    )
    assert match is not None, "could not find atom_error constant in tests/csrc/rdna_wmma_bounds.h"
    c_atom_error = Fraction(match.group(1)) * EPSILON
    for ident in (GFX1151_WMMA_FOLDED_F16, GFX1151_WMMA_F16, GFX1151_WMMA_BF16):
        assert ARITHMETIC_MODELS[ident].atom_error == c_atom_error


def test_rdna_validator_has_single_home():
    """Rule 4: check_rdna_wmma_arith shares the exact constants and validator with arithmetic_models/fp4_arithmetic."""
    from csrc import check_rdna_wmma_arith
    from tessera import arithmetic_models, fp4_arithmetic

    assert check_rdna_wmma_arith.SCHEMA == arithmetic_models.RDNA_WMMA_RECEIPT_SCHEMA == fp4_arithmetic.RDNA_WMMA_RECEIPT_SCHEMA
    assert tuple(check_rdna_wmma_arith.RNE_BITS) == arithmetic_models.RDNA_RNE_BITS == fp4_arithmetic.RDNA_RNE_BITS
    assert tuple(check_rdna_wmma_arith.STRIX_TIES) == arithmetic_models.RDNA_STRIX_TIES == fp4_arithmetic.RDNA_STRIX_TIES
    assert check_rdna_wmma_arith.BIAS_CASES == arithmetic_models.RDNA_BIAS_CASES == fp4_arithmetic.RDNA_BIAS_CASES
    assert dict(check_rdna_wmma_arith.MODELS) == dict(arithmetic_models.RDNA_RECEIPT_MODELS) == dict(fp4_arithmetic.RDNA_RECEIPT_MODELS)
    assert check_rdna_wmma_arith.OPCODE == arithmetic_models.RDNA_OPCODE_PREFIX == fp4_arithmetic.RDNA_OPCODE_PREFIX
    assert check_rdna_wmma_arith.validate is arithmetic_models.validate_rdna_wmma_receipt is fp4_arithmetic.validate_rdna_wmma_receipt


def test_live_gfx1201_silicon_receipt_qualifies_models_and_contract(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if (
        not torch.version.hip
        or not torch.cuda.is_available()
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201"
    ):
        pytest.skip("requires live ROCm gfx1201 silicon")
    if not shutil.which("hipcc"):
        pytest.skip("requires hipcc on PATH for live gfx1201 receipt emission")

    # Exercise a real device allocation and emit a fresh live gfx1201 silicon receipt.
    probe_tensor = torch.ones((16, 16), dtype=torch.float16, device="cuda")
    assert float((probe_tensor @ probe_tensor).sum().item()) == 16.0 * 16.0 * 16.0

    receipt_path = tmp_path / "gfx1201_live_receipt.json"
    subprocess.run(
        [sys.executable, str(RDNA_ARITH_DRIVER), "--target", "gfx1201", "--json-out", str(receipt_path)],
        check=True,
    )
    live_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    for ident in (GFX1201_WMMA_FP8, GFX1201_WMMA_FOLDED_F16, GFX1201_WMMA_BF16):
        model = require_silicon_arithmetic_receipt(live_receipt, identity=ident)
        assert model.platform == "gfx1201"
        bound = derive_model_bound(Fraction(289, 4), k=64, identity=ident, receipt=live_receipt)
        assert bound["atoms"] == 4 and Fraction(bound["absolute_bound"]) >= Fraction(bound["exact_bound"]) > 0

    payload, _, rule_path, summary_path, _ = _mint_rdna_a4_contract(
        tmp_path, monkeypatch, arch="gfx1201", identity=GFX1201_WMMA_FOLDED_F16, receipt_payload=live_receipt
    )
    contract_module.validate_serving_contract(payload)
    contract_module.check_arithmetic_receipts(
        payload,
        tmp_path,
        rule_path,
        summaries=[summary_path],
        expected_rdna_source_sha256=_in_tree_rdna_source_sha256(),
    )
