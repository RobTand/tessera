"""The HIP producer ISA gate sees every float multiply-add spelling (tessera#481).

``tests/csrc/check_hip_producer_isa.py`` proves that the gfx1201 producer kernels
hold no contraction by matching each disassembled mnemonic against
``CONTRACTED``. A spelling the pattern misses is a contraction the gate cannot
see. llvm-objdump prints VOP2 and VOP3 forms with ``_e32`` and ``_e64``
suffixes, so the pattern is held to those, to the dual-issue, packed, SALU and
mixed-precision forms, to the legacy and DX9-zero multiplies, to float dot
products and to every WMMA with a float result. Exact float opcodes, integer
WMMA and integer address arithmetic must pass. A list of Triton code objects
with none of a cost kernel is a failure, because an audit of nothing passes.

The gate must also read what the disassembly holds. Complete ``llvm-objdump -d``
text goes through the gate's own parser and checks: a contraction in slot 2 of
a dual-issue line, a float WMMA, or a contraction in a function that is not a
kernel (a device function the compiler did not inline) fails the gate, and a
kernel with no instruction fails it too.

The LDS budget is 64 KiB of static plus dynamic LDS. A Triton kernel's dynamic
LDS is the ``shared`` of its launch metadata, which must exist. A native
kernel's is the value of the constant in its source that bounds its launches,
so raising ``kSmemScratchBytes`` past the budget fails the gate.
"""
import json
from pathlib import Path
import re

import pytest

from csrc.check_hip_producer_isa import (CONTRACTED, DYNAMIC_LDS, SRC, judge, mnemonics, native_dynamic,
                                         triton_code_objects, triton_dynamic)

FLOAT_MULTIPLY_ADD = (
    "v_fma_f32", "v_fmac_f32_e32", "v_fmac_f32_e64", "v_fmac_f32_dpp", "v_dual_fmac_f32",
    "v_dual_fmaak_f32", "v_dual_fmamk_f32", "v_dual_dot2acc_f32_f16",
    "v_fmaak_f32", "v_fmamk_f32", "v_pk_fma_f32", "v_pk_fma_f16", "v_fma_f64", "v_fma_f16", "v_fmac_f16_e32",
    "v_fma_mix_f32", "v_fma_mixlo_f16", "s_fmac_f32", "s_fmaak_f32", "v_mad_f32", "v_mac_f32_e32",
    "v_dot2_f32_f16", "v_dot2_f32_bf16", "v_mul_legacy_f32_e32", "v_mul_dx9_zero_f32_e64",
    "v_fma_dx9_zero_f32", "v_wmma_f32_16x16x16_f16", "v_wmma_f32_16x16x16_bf16", "v_wmma_f16_16x16x16_f16",
    "v_wmma_bf16_16x16x16_bf16", "v_wmma_bf16f32_16x16x32_bf16", "v_wmma_f32_16x16x16_fp8_fp8",
    "v_wmma_scale_f32_16x16x128_f8f6f4", "v_swmmac_f32_16x16x32_f16", "v_swmmac_bf16_16x16x32_bf16",
)
EXACT = (
    "v_mul_f32_e32", "v_mul_f32_e64", "v_dual_mul_f32", "v_add_f32_e32", "v_sub_f32_e64",
    "v_dual_add_f32", "v_dual_min_num_f32", "v_mad_u32_u24", "v_mad_co_u64_u32", "v_mad_co_i64_i32",
    "v_dot4_i32_iu8", "v_cvt_f32_f16", "v_cmp_lt_f32_e64", "v_wmma_i32_16x16x16_iu8",
    "v_swmmac_i32_16x16x32_iu4",
)
#: ``compute_pgm_rsrc1`` with fp32 rounding to nearest even (0) and denormals kept (3).
RSRC1 = 3 << 16


@pytest.mark.parametrize("op", FLOAT_MULTIPLY_ADD)
def test_every_float_multiply_add_spelling_is_refused(op):
    assert CONTRACTED.match(op)


@pytest.mark.parametrize("op", EXACT)
def test_exact_float_and_integer_opcodes_pass(op):
    assert not CONTRACTED.match(op)


def test_a_list_without_a_cost_kernel_fails():
    pack, best, asm = (Path("a/_pack_body_uniform_kernel.hsaco"), Path("b/_run_best.hsaco"),
                       Path("b/_run_best.amdgcn"))
    with pytest.raises(SystemExit, match="nothing would be audited"):
        triton_code_objects([pack, asm], {"_run_best"})
    assert triton_code_objects([pack, best, asm], {"_run_best"}) == [best]


def kernel(name, static=0):
    """The ``amdhsa.kernels`` entry of a wave32 kernel with no scratch and ``static`` bytes of LDS."""
    return {".name": name, ".wavefront_size": 32, ".vgpr_count": 8, ".group_segment_fixed_size": static,
            ".private_segment_fixed_size": 0, ".sgpr_spill_count": 0, ".vgpr_spill_count": 0}


def disassembly(*functions):
    """``llvm-objdump -d --mcpu=gfx1201`` text of ``(symbol, instruction lines)`` functions."""
    text = "/tmp/co.hsaco:\tfile format elf64-amdgpu\n\nDisassembly of section .text:\n"
    for base, (symbol, lines) in zip(range(0x1800, 1 << 20, 0x100), functions):
        text += f"\n{base:016x} <{symbol}>:\n" + "".join(
            f"\t{line:<58} // {base + 8 * i:012X}: BFC70000\n" for i, line in enumerate(lines))
    return text


def failures(text, kernels=(kernel("k"),), dynamic=()):
    names = [k[".name"] for k in kernels]
    return judge(mnemonics(text), list(kernels), dict.fromkeys(names, RSRC1), dynamic, "t")[1]


KERNEL = ["s_load_b64 s[2:3], s[0:1], 0x30", "v_dual_add_f32 v16, v18, v14 :: v_dual_cndmask_b32 v13, 0xff800000, v15",
          "v_mul_f32_e32 v1, v2, v3", "s_cbranch_scc0 583", "s_endpgm"]
CONTRACTIONS = {
    "dual-issue slot 2": [("k", ["v_dual_add_f32 v255, -1, v4 :: v_dual_fmac_f32 v6, src_scc, v5", *KERNEL])],
    "float WMMA": [("k", ["v_wmma_f32_16x16x16_f16 v[0:7], v[8:11], v[12:15], v[0:7]", *KERNEL])],
    "helper function": [("k", ["s_swappc_b64 s[30:31], s[16:17]", *KERNEL]),
                        ("_ZN12_GLOBAL__N_14stepEff", ["v_fma_f32 v0, v1, v2, v3", "s_setpc_b64 s[30:31]"])],
}


@pytest.mark.parametrize("functions", CONTRACTIONS.values(), ids=CONTRACTIONS)
def test_a_contraction_anywhere_in_the_text_fails_the_gate(functions):
    assert any("float multiply-add" in failure for failure in failures(disassembly(*functions)))


def test_exact_kernels_and_helpers_pass_the_gate():
    text = disassembly(("k", ["v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[0:7]", *KERNEL]),
                       ("_ZN12_GLOBAL__N_14stepEff", ["v_mul_f32_e32 v0, v1, v2", "s_setpc_b64 s[30:31]"]))
    assert failures(text) == []


def test_a_kernel_with_no_instruction_fails_the_gate():
    assert failures(disassembly(("other", ["s_endpgm"]))) == ["t k: no instruction disassembled"]


def test_a_triton_kernel_holds_the_lds_its_launch_metadata_requests(tmp_path):
    hsaco, text = tmp_path / "_run_best.hsaco", disassembly(("_run_best", KERNEL))
    for shared, expected in ((1024, []), (40 * 1024, ["t _run_best: LDS 30720 static + 40960 dynamic exceeds 65536"])):
        hsaco.with_suffix(".json").write_text(json.dumps({"name": "_run_best", "shared": shared}))
        assert failures(text, (kernel("_run_best", static=30 * 1024),), triton_dynamic(hsaco)) == expected


def test_a_triton_kernel_without_launch_metadata_fails_closed(tmp_path):
    with pytest.raises(SystemExit, match="no Triton launch metadata _run_best.json"):
        triton_dynamic(tmp_path / "_run_best.hsaco")


@pytest.mark.parametrize("source", DYNAMIC_LDS)
def test_every_native_lds_bound_is_a_constant_of_its_source(source):
    assert native_dynamic(source, (SRC / "tessera" / "csrc" / source).read_text())[1] == []


@pytest.mark.parametrize("spec", ["9SingleFanINS_7FanSpecILi2ELi1ELi1ELi1024EEELb1E",
                                  "9SingleFanINS_7FanSpecILi2ELi2ELi2ELi1024EEELb1E",
                                  "7FanSpecILi2ELi2ELi1ELi1024E"])
def test_indexed_fan_charges_the_table_and_minima(spec):
    name = "viterbi_fan_kernelINS_" + spec + "EELb1EEEv"
    dynamic, bad = native_dynamic("window_viterbi.cu", (SRC / "tessera/csrc/window_viterbi.cu").read_text())
    text = disassembly((name, KERNEL))
    assert not bad and not failures(text, (kernel(name, 256),), dynamic)
    assert failures(text, (kernel(name, 14337),), dynamic) == [
        f"t {name}: LDS 14337 static + 51200 dynamic exceeds 65536"]


def test_raising_a_native_lds_constant_raises_the_audited_lds():
    general = kernel("_ZN12_GLOBAL__N_126tcq_viterbi_general_kernelILi1ELi2ELb1EEEvNS_4ArgsE", static=2048)
    text = disassembly((general[".name"], KERNEL))
    source = (SRC / "tessera" / "csrc" / "tcq_viterbi.cu").read_text()
    raised, count = re.subn(r"(?m)^(constexpr int64_t kSmemScratchBytes = )[^;]+;", r"\g<1>80 * 1024;", source)
    assert count == 1
    for text_of_source, expected in ((source, []), (raised, [f"t {general['.name']}: LDS 2048 static + 81920 "
                                                              "dynamic exceeds 65536"])):
        dynamic, bad = native_dynamic("tcq_viterbi.cu", text_of_source)
        assert bad == [] and failures(text, (general,), dynamic) == expected
