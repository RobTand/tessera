"""Shared routed decode tables (tessera#2560).

A WINDOW table is a pure function of its generator, so every expert of a
stack, and gate and up, usually read the same bytes.  The routed kernels
take a ``[1, 2^L]`` table that every expert reads (loaded once per CTA) and,
when gate and up pass one tensor, hold one shared-memory table.  These CPU
tests compile the kernel's own layout arithmetic and pin the Python mirror
to it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera import routed_fused as rf                   # noqa: E402
from tessera import routed_fused_e2m1 as fe              # noqa: E402

SOURCE = Path(rf.__file__).with_name("serving") / "csrc" / "routed_fused_window.cu"

_MAIN = r"""
int main() {
#if TESSERA_ROUTED_FUSED_FP4
    for (int mode = 0; mode < 3; ++mode)
        for (int sw = 4; sw <= SLOT_WORDS_MAX; sw += 4)
            for (int shared = 0; shared < 2; ++shared)
                std::printf("%d %d %d 0 %d %d\n", mode, sw, BM, shared, fp4::smem_bytes(mode, sw, shared));
#else
    for (int mode = 0; mode < 3; ++mode)
        for (int sw = 4; sw <= SLOT_WORDS_MAX; sw += 4)
            for (int bm : {BM, BM_WIDE})
                for (int paired = 0; paired < 2; ++paired)
                    for (int shared = 0; shared < 2; ++shared)
                        if (!paired || (FAMILY_MMA8 && mode != 1 && sw == 8 && bm == BM_WIDE))
                            std::printf("%d %d %d %d %d %d\n", mode, sw, bm, paired, shared,
                                        launch_smem_bytes(mode, sw, bm, paired, shared));
#endif
}
"""


def _layout_program() -> str:
    """The kernel source's constants and shared-memory layout, host-compiled."""
    source = SOURCE.read_text()
    outer = source[source.index("namespace {"):source.index("// Runtime shape rule shared")]
    fp4 = source[source.index("namespace fp4 {"):source.index("// Every pair of rates 1..8 fits")]
    return ("#include <cstdint>\n#include <cstdio>\n#include <initializer_list>\n#include <type_traits>\n"
            "#define __host__\n#define __device__\n" + outer
            + "#if TESSERA_ROUTED_FUSED_FP4\n" + fp4 + "}\n#endif\n}\n" + _MAIN)


@pytest.mark.parametrize("library", ["value", "e4m3", "e4m3mma", "e2m1"])
def test_kernel_layout_holds_one_table_when_gate_and_up_share_it(tmp_path, library):
    """The kernel's launch shared memory, compiled from its source, equals
    the Python mirror at every slot, width and paired shape, and a shared
    gate/up table drops exactly one table: 32 KiB on the 16-bit libraries,
    16 KiB on the E4M3 instruction and the E2M1 code table.  The down launch
    holds one table either way."""
    defines = {"value": [], "e4m3": ["-DTESSERA_ROUTED_FUSED_FP8=1"],
               "e4m3mma": ["-DTESSERA_ROUTED_FUSED_FP8=1", "-DTESSERA_ROUTED_FUSED_MMA8=1",
                           f"-DTESSERA_ROUTED_FUSED_MMA8_A_RING={rf.MMA8_A_RING}"],
               "e2m1": ["-DTESSERA_ROUTED_FUSED_FP4=1"]}[library]
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler, "the layout test requires a C++ compiler"
    binary = tmp_path / "layout"
    subprocess.run([compiler, "-std=c++17", "-DTESSERA_ROUTED_FUSED_FP8=0", *defines, "-x", "c++", "-",
                    "-o", str(binary)], input=_layout_program(), text=True, check=True)
    rows = [tuple(int(v) for v in line.split()) for line in
            subprocess.check_output([str(binary)], text=True).splitlines()]
    mma8 = library == "e4m3mma"
    table = rf.TABLE_ENTRIES * (1 if mma8 or library == "e2m1" else 2)
    by_key = {}
    for mode, sw, bm, paired, shared, need in rows:
        want = (fe.smem_bytes(mode, sw, shared=bool(shared)) if library == "e2m1" else
                rf.launch_smem_bytes(mode, sw, mma8=mma8, bm=bm, paired=bool(paired), shared=bool(shared)))
        assert need == want, (library, mode, sw, bm, paired, shared)
        by_key[mode, sw, bm, paired, shared] = need
    assert rows and len(by_key) == len(rows)
    for (mode, sw, bm, paired, shared), need in by_key.items():
        if shared:
            assert by_key[mode, sw, bm, paired, 0] - need == (0 if mode == 2 else table)
    assert {by_key[0, 8, rf.BM, 0, 0] - by_key[0, 8, rf.BM, 0, 1]} == {
        {"value": 32768, "e4m3": 32768, "e4m3mma": 16384, "e2m1": 16384}[library]}
