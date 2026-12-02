"""Keep all 32 lanes active through each probe's WMMA instruction."""
import pytest


@pytest.mark.parametrize("arch,kernel,kind", [
    ("gfx1151", "f16", "f16"),
    ("gfx1151", "bf16", "bf16"),
    ("gfx1201", "folded_f16", "f16"),
    ("gfx1201", "fp8_fp8", "fp8_fp8"),
])
def test_wmma_precedes_exec_mask(arch, kernel, kind):
    from csrc.check_rdna_wmma_arith import inspect

    notes = f"""amdhsa.kernels:
  - .args: []
    .name: {kernel}
    .sgpr_count: 16
    .vgpr_count: 24
    .private_segment_fixed_size: 0
    .sgpr_spill_count: 0
    .vgpr_spill_count: 0
    .wavefront_size: 32
amdhsa.target: amdgcn-amd-amdhsa--{arch}
"""
    symbol = f"0000000000003400 <{kernel}>:\n"
    opcode = "v_wmma_f32_16x16x16_" + kind
    wmma = opcode + " v[8:15], v[0:3], v[4:7], v[8:15]\n"
    for mask in ("v_cmpx_eq_u32_e32 0, v0", "s_and_saveexec_b32 s7, vcc_lo",
                 "s_and_b32 exec_lo, exec_lo, s7", "s_mov_b32 exec_lo, s7",
                 "s_andn2_wrexec_b64 s[0:1], s[2:3]"):
        prefix = symbol + "s_and_b32 s3, exec_lo, s2\n"
        good = inspect(arch, notes, prefix + wmma + mask + "\n")
        assert good[kernel]["isa"] == [opcode]
        with pytest.raises(ValueError, match=rf"{kernel}.*EXEC.*before.*WMMA"):
            inspect(arch, notes, prefix + mask + "\n" + wmma)
        with pytest.raises(ValueError, match=rf"{kernel}.*EXEC.*before.*WMMA"):
            inspect(arch, notes, prefix + wmma + mask + "\n" + wmma)
