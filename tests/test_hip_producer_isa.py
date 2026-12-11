"""The HIP producer ISA gate sees every float multiply-add spelling (tessera#481).

``tests/csrc/check_hip_producer_isa.py`` proves that the gfx1201 producer kernels
hold no contraction by matching each disassembled mnemonic against
``CONTRACTED``. A spelling the pattern misses is a contraction the gate cannot
see. llvm-objdump prints VOP2 and VOP3 forms with ``_e32`` and ``_e64``
suffixes, so the pattern is held to those, to the dual-issue, packed, SALU and
mixed-precision forms, to the legacy and DX9-zero multiplies, and to float dot
products. Exact float opcodes and integer address arithmetic must pass. A
Triton cache with no code object of a cost kernel is a failure, because an
audit of nothing passes.
"""
import pytest

from csrc.check_hip_producer_isa import CONTRACTED, triton_code_objects

FLOAT_MULTIPLY_ADD = (
    "v_fma_f32", "v_fmac_f32_e32", "v_fmac_f32_e64", "v_fmac_f32_dpp", "v_dual_fmac_f32",
    "v_fmaak_f32", "v_fmamk_f32", "v_pk_fma_f32", "v_fma_f64", "v_fma_f16", "v_fmac_f16_e32",
    "v_fma_mix_f32", "v_fma_mixlo_f16", "s_fmac_f32", "s_fmaak_f32", "v_mad_f32", "v_mac_f32_e32",
    "v_dot2_f32_f16", "v_dot2_f32_bf16", "v_mul_legacy_f32_e32", "v_mul_dx9_zero_f32_e64",
    "v_fma_dx9_zero_f32",
)
EXACT = (
    "v_mul_f32_e32", "v_mul_f32_e64", "v_dual_mul_f32", "v_add_f32_e32", "v_sub_f32_e64",
    "v_mad_u32_u24", "v_mad_co_u64_u32", "v_mad_co_i64_i32", "v_dot4_i32_iu8", "v_cvt_f32_f16",
    "v_cmp_lt_f32_e64",
)


@pytest.mark.parametrize("op", FLOAT_MULTIPLY_ADD)
def test_every_float_multiply_add_spelling_is_refused(op):
    assert CONTRACTED.match(op)


@pytest.mark.parametrize("op", EXACT)
def test_exact_float_and_integer_opcodes_pass(op):
    assert not CONTRACTED.match(op)


def test_a_cache_without_a_cost_kernel_fails(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "_pack_body_uniform_kernel.hsaco").write_bytes(b"")
    with pytest.raises(SystemExit, match="nothing would be audited"):
        triton_code_objects(tmp_path, {"_run_best"})
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "_run_best.hsaco").write_bytes(b"")
    assert triton_code_objects(tmp_path, {"_run_best"}) == [tmp_path / "b" / "_run_best.hsaco"]
