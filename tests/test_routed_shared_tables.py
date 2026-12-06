"""Shared routed decode tables (tessera#2560).

A WINDOW table is a pure function of its generator, so every expert of a
stack, and gate and up, usually read the same bytes.  The routed kernels
take a ``[1, 2^L]`` table that every expert reads (loaded once per CTA) and,
when gate and up pass one tensor, hold one shared-memory table.  These CPU
tests compile the kernel's own layout arithmetic and pin the Python mirror
to it.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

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


#: The instantiated pairs, their slots, tables, stages and shared memory, and
#: the published gate/up maxima, for the three LUT libraries.
_RATES_MAIN = r"""
int main() {
    std::printf("M %d %d %d %d\n", RATE_MAX, ROUTED_RATE_MAX, gate_up_rate_max(false), gate_up_rate_max(true));
    for (int mode : {0, 2})
        for (int r = RATE_MIN; r <= RATE_MAX; ++r)
            for (int two = 0; two < 2; ++two) {
                const int sw = pair_slot_words(r, two);
                std::printf("R %d %d %d %d %d %d %d %d %d\n", mode, r, two, sw, holds_up_table(sw),
                            word_stages(mode, sw), launch_smem_bytes(mode, sw), launch_decodes(mode, r, two),
                            launch_decodes(mode, r, two, true));
            }
}
"""

_DEFINES = {"value": [], "e4m3": ["-DTESSERA_ROUTED_FUSED_FP8=1"],
            "e4m3mma": ["-DTESSERA_ROUTED_FUSED_FP8=1", "-DTESSERA_ROUTED_FUSED_MMA8=1",
                        f"-DTESSERA_ROUTED_FUSED_MMA8_A_RING={rf.MMA8_A_RING}"],
            "e2m1": ["-DTESSERA_ROUTED_FUSED_FP4=1"]}


def _layout_program(main: str = _MAIN) -> str:
    """The kernel source's constants and shared-memory layout, host-compiled."""
    source = SOURCE.read_text()
    outer = source[source.index("namespace {"):source.index("constexpr int BAR_FULL0")]
    fp4 = source[source.index("namespace fp4 {"):source.index("// Every pair of rates 1..8 fits")]
    return ("#include <cstdint>\n#include <cstdio>\n#include <initializer_list>\n#include <type_traits>\n"
            "#define __host__\n#define __device__\n" + outer
            + "#if TESSERA_ROUTED_FUSED_FP4\n" + fp4 + "}\n#endif\n}\n" + main)


def _run_layout(tmp_path, library, main=_MAIN):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler, "the layout test requires a C++ compiler"
    binary = tmp_path / "layout"
    subprocess.run([compiler, "-std=c++17", "-DTESSERA_ROUTED_FUSED_FP8=0", *_DEFINES[library], "-x", "c++", "-",
                    "-o", str(binary)], input=_layout_program(main), text=True, check=True)
    return subprocess.check_output([str(binary)], text=True).splitlines()


@pytest.mark.parametrize("library", ["value", "e4m3", "e4m3mma", "e2m1"])
def test_kernel_layout_holds_one_table_when_gate_and_up_share_it(tmp_path, library):
    """The kernel's launch shared memory, compiled from its source, equals
    the Python mirror at every slot, width and paired shape, and a shared
    gate/up table drops exactly one table: 32 KiB on the 16-bit libraries,
    16 KiB on the E4M3 instruction and the E2M1 code table.  The down launch
    holds one table either way, and so does a gate/up slot with no room for
    two (:func:`routed_fused.holds_up_table`)."""
    rows = [tuple(int(v) for v in line.split()) for line in _run_layout(tmp_path, library)]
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
            two = mode != 2 and (library == "e2m1" or rf.holds_up_table(sw, mma8=mma8))
            assert by_key[mode, sw, bm, paired, 0] - need == (table if two else 0)
    assert {by_key[0, 8, rf.BM, 0, 0] - by_key[0, 8, rf.BM, 0, 1]} == {
        {"value": 32768, "e4m3": 32768, "e4m3mma": 16384, "e2m1": 16384}[library]}


@pytest.mark.parametrize("library", ["value", "e4m3", "e4m3mma"])
def test_the_value_gate_up_launch_reads_rates_9_to_14_from_one_table(tmp_path, library):
    """The pairs each library instantiates, compiled from the kernel source,
    are the ones the host admits.  A gate/up slot whose two tables do not fit
    sm_121's block at WORD_STAGES_MIN holds one table, at three word stages;
    on the value library that is every slot of rates 9..14 (and the 8/9
    pair), so its routed launches decode every rate its dense launch does,
    gate/up only where gate and up share the table.  The E4M3 libraries stop
    at 8 and every gate/up slot they instantiate holds both tables, so their
    layout does not move.  The library's published maxima are the host's."""
    lines = [line.split() for line in _run_layout(tmp_path, library, _RATES_MAIN)]
    family = "value" if library == "value" else "e4m3"
    mma8 = library == "e4m3mma"
    (rate_max, routed_max, two_max, shared_max), *rows = [tuple(int(v) for v in line[1:]) for line in lines]
    assert (rate_max, routed_max) == (rf.DENSE_RATE_MAX[family], rf.ROUTED_RATE_MAX[family])
    assert two_max == max(rf.routed_lane_rates(library)) == 8
    assert shared_max == max(rf.routed_lane_rates(library, shared=True)) == routed_max
    assert rf.routed_lane_rates(library, shared=True) == tuple(range(1, routed_max + 1))
    one_table = {}
    for mode, r, two, sw, holds, stages, smem, routed, dense in rows:
        assert holds == rf.holds_up_table(sw, mma8=mma8), (mode, r, two)
        assert stages == rf.word_stages(mode, sw, mma8=mma8), (mode, r, two)
        assert smem == rf.launch_smem_bytes(mode, sw, mma8=mma8), (mode, r, two)
        fits = smem <= rf.SM121_MAX_DYNAMIC_SMEM
        assert routed == (r + two <= routed_max and fits), (mode, r, two)
        assert dense == (r + two <= rate_max and fits), (mode, r, two)
        if mode == 0 and routed and not holds:
            one_table[r, two] = (sw, stages, smem)
    if library != "value":
        assert one_table == {}
        return
    # the receipt: the 8/9 pair and every rate-9..14 slot hold one table at three stages
    assert sorted(one_table) == [(8, 1)] + [(r, t) for r in range(9, 15) for t in (0, 1) if r + t <= 14]
    assert {v for v in one_table.values()} == {(20, 3, 74_192), (24, 3, 77_264), (28, 3, 80_336)}
    # two tables need 101,840 B at the 20-word slot even at two stages
    why = rf.gate_up_tables_refusal(20, shared=False)
    assert "101840" in why and "one table" in why and "differ" in why
    assert rf.gate_up_tables_refusal(20, shared=True) is None
    assert rf.gate_up_tables_refusal(16, shared=False) is None


def test_pricing_restates_the_routed_rate_ceiling():
    from tessera.resident_pricing import ROUTED_RATE_MAX

    assert ROUTED_RATE_MAX == {"TESSERA_BF16": rf.ROUTED_RATE_MAX["value"],
                               "TESSERA_FP8": rf.ROUTED_RATE_MAX["e4m3"],
                               "TESSERA_NVFP4": rf.ROUTED_RATE_MAX["e2m1"]}


def _compile(tmp_path, program, name, *defines):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler, "these tests require a C++ compiler"
    binary = tmp_path / name
    subprocess.run([compiler, "-std=c++17", "-pthread", *defines, "-x", "c++", "-", "-o", str(binary)],
                   input=program, text=True, check=True)
    return subprocess.check_output([str(binary)], text=True)


def test_one_specialization_opts_in_at_the_two_table_size(tmp_path):
    """A shared gate/up launch needs one table less than a distinct one of
    the same specialization, and the opt-in attribute is set once per device.
    So the launchers opt in at the two-table size whichever launch comes
    first, and launch at the size the tables need."""
    import re

    source = SOURCE.read_text()
    start = source.index("\n}", source.index("int max_dynamic_smem_bytes(")) + 2
    ceil_start = source.index("constexpr int64_t ceil_blocks(")
    variant = source[start:source.index("\n}", source.index("void launch_variant(", start)) + 2]
    fp4 = source.index("template <int MODE, bool DENSE, bool SPLIT, int RL, bool TWO>\nvoid launch_pair(")
    launchers = variant + "\n" + source[fp4:source.index("\n}", fp4) + 2]
    launchers = re.sub(r"^ *routed_fused\w*kernel<.*<<<grid, THREADS, smem, stream>>>\(p\);", "launched.push_back(smem);",
                       launchers, flags=re.MULTILINE)
    program = r"""
#include <cstdio>
#include <mutex>
#include <type_traits>
#include <vector>
namespace c10::cuda { int current_device() { return 0; } int device_count() { return 1; } }
using cudaStream_t = int;
struct Params { int slot_words, rows_x, dense_sb_group, gate_up_shared; };
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 0;
std::vector<int> opted, launched;
template <auto...> void routed_fused_kernel() {}
template <auto...> void routed_fused_fp4_kernel() {}
int cudaFuncSetAttribute(void(*)(), int, int bytes) { opted.push_back(bytes); return 0; }
#define C10_CUDA_CHECK(call) (void)(call)
#define C10_CUDA_KERNEL_LAUNCH_CHECK()
int launch_smem_bytes(int, int, int, bool, bool shared = false) { return 90000 - (shared ? 32768 : 0); }
int smem_bytes(int, int, bool shared = false) { return 60000 - (shared ? 16384 : 0); }
""" + source[ceil_start:source.index("\n}", ceil_start) + 2] + "\n" + launchers + r"""
int main() {
    for (int shared : {1, 0}) launch_variant<false,0,false,false,4,false,64,false>({8, 0, 0, shared}, 1, 0);
    for (int shared : {1, 0}) launch_pair<0,false,false,4,false>({8, 0, 0, shared}, 1, 0);
    for (int v : opted) std::printf("o%d ", v);
    for (int v : launched) std::printf("l%d ", v);
}
"""
    assert _compile(tmp_path, program, "opt-in").split() == [
        "o90000", "o60000", "l57232", "l90000", "l43616", "l60000"]


# ----------------------------------------------------------------------------- one table, held once

def _flip(packed, role, expert, family):
    """Change one table entry of ``expert`` in ``role``: the bf16 sign bit
    (+0 becomes -0, which a float compare calls equal) or one code byte."""
    bundle = getattr(packed, role)
    if family == "value":
        bundle.table_all.view(torch.int16)[expert, 7] ^= -32768
    else:
        bundle.codes_all[expert, 7] ^= 1


@pytest.mark.parametrize("family,choice,element_bytes", [("value", None, 2), ("e4m3", "f16", 2),
                                                          ("e4m3", "e4m3", 1)])
@pytest.mark.parametrize("flip,shapes,owners", [
    (None, (1, 1, 1), (0, 0, 0)),
    (("down", 2), (1, 1, 4), (0, 0, 2)),
    (("up", 0), (1, 4, 1), (0, 1, 0)),
    (("gate", 3), (4, 1, 1), (0, 1, 1)),
])
def test_composed_tables_are_held_once_and_fall_back_per_expert(monkeypatch, family, choice, element_bytes,
                                                                  flip, shapes, owners):
    """Equal tables are one ``[1, 2^L]`` tensor that gate, up and down share;
    one changed entry in one expert keeps that projection's ``[E, 2^L]``
    table and its own storage.  The owner's resident bytes charge each held
    table once."""
    from routed_window_classes_support import allow_cpu, descriptors, projection
    from tessera.native_window_moe import PackedWindowMoeBundles

    allow_cpu(monkeypatch)
    if choice is not None:
        monkeypatch.setenv(rf.ENV_E4M3_MMA, choice)
    packed = PackedWindowMoeBundles(*[projection(family=family) for _ in range(3)], family=family,
                                    expert_classes=descriptors())
    if flip is not None:
        _flip(packed, *flip, family)
    adapter = packed.adapter()
    held = (adapter.table_gate, adapter.table_up, adapter.table_down)
    assert tuple(int(t.shape[0]) for t in held) == shapes
    assert all(t.element_size() == element_bytes and t.shape[1] == rf.TABLE_ENTRIES for t in held)
    assert all(held[i] is held[owner] for i, owner in enumerate(owners))
    for i, table in enumerate(held):
        if owners[i] == i:
            assert table.untyped_storage().nbytes() == table.numel() * element_bytes
        want = rf.compose_table(getattr(packed, ("gate", "up", "down")[i]), adapter.library)
        assert torch.equal(table.view(torch.uint8), want[: table.shape[0]].view(torch.uint8))
    for cls in adapter.classes:
        for role, table in zip(("gate", "up", "down"), held):
            view = getattr(cls, f"table_{role}")
            assert view.untyped_storage().data_ptr() == table.untyped_storage().data_ptr()
            assert int(view.shape[0]) == (1 if table.shape[0] == 1 else cls.end - cls.start)
    tables = sum(t.numel() * element_bytes for i, t in enumerate(held) if owners[i] == i)
    owner = packed.native_owner()
    from tessera.serving.residency import resident_storage_bytes
    assert resident_storage_bytes(owner.named_tensors()) == resident_storage_bytes(
        (n, t) for n, t in owner.named_tensors() if "table" not in n.split(".")[-1]) + tables


@pytest.mark.parametrize("flips,shared", [
    ((), True),                                   # one [1, 2^L] table for all three
    ((("down", 2),), True),                       # down alone differs
    ((("up", 0),), False),                        # up differs in one expert
    ((("gate", 3), ("up", 3)), True),             # per-expert tables, gate == up in every expert
])
def test_the_load_predicate_reads_the_whole_stacks_gate_up_sharing(monkeypatch, flips, shared):
    """Every class launch passes the stack's held tables, so the class
    predicate is told whether gate and up share a table in the WHOLE stack
    (:func:`routed_fused.shared_tables`), not in its class view."""
    from routed_window_classes_support import allow_cpu, descriptors, projection
    from tessera.native_window_moe import PackedWindowMoeBundles

    allow_cpu(monkeypatch)
    seen = []
    monkeypatch.setattr(rf, "fused_routed_window_supported", lambda *args: seen.append(args[3]))
    packed = PackedWindowMoeBundles(*[projection() for _ in range(3)], family="value",
                                    expert_classes=descriptors())
    for flip in flips:
        _flip(packed, *flip, "value")
    adapter = packed.adapter()
    assert (adapter.table_up is adapter.table_gate) == shared
    assert seen == [shared] * len(descriptors())


def _layouts(keys):
    return [{"group": "w2" if p == "down_proj" else "w13", "projection": p, "expert": e, "rows": 128,
             "cols": 128, "rates": (4,) * 128, "window_bits": 14, "table_sha256": key}
            for p, row in zip(("gate_proj", "up_proj", "down_proj"), keys) for e, key in enumerate(row)]


def _lut_price(family, layouts, *, element_bytes, library, class_count=1):
    from tessera.resident_pricing import lut_stack_resident_bytes

    return lut_stack_resident_bytes(family, 4, layouts, class_count=class_count, tile_rows=512,
                                    table_element_bytes=element_bytes, table_plan=rf.routed_table_plan,
                                    tables_refusal=lambda parts, plan: rf.stack_tables_refusal(parts, plan, library))


@pytest.mark.parametrize("element_bytes", [1, 2])
def test_lut_stack_price_charges_each_held_table_once(element_bytes):
    library = "e4m3mma" if element_bytes == 1 else "e4m3"

    def price(keys):
        return sum(_lut_price("TESSERA_FP8", _layouts(keys), element_bytes=element_bytes, library=library))

    table = element_bytes << 14
    same = ("t",) * 4
    shared = price([same] * 3)
    assert price([same, same, ("t", "t", "u", "t")]) - shared == 4 * table
    assert price([same, ("u",) * 4, same]) - shared == table
    assert price([tuple("abcd"), tuple("efgh"), tuple("ijkl")]) - shared == 11 * table
    with pytest.raises(ValueError, match="table_sha256"):
        _lut_price("TESSERA_FP8", [{k: v for k, v in part.items() if k != "table_sha256"}
                                   for part in _layouts([same] * 3)], element_bytes=element_bytes, library=library)
    layouts = _layouts([same] * 3)
    for broken, why in ((layouts[1:], r"gate_proj has no table key for expert\(s\) \[0\]"),
                        (layouts[:8], r"down_proj has no table key for expert\(s\) \[0, 1, 2, 3\]"),
                        (layouts + [layouts[5]], "up_proj expert 1 is priced twice"),
                        (layouts + [dict(layouts[9], expert=4)], "down_proj expert 4 is outside 0..3"),
                        (layouts + [dict(layouts[0], projection="gate_up_proj")], "'gate_up_proj' is not one of")):
        with pytest.raises(ValueError, match=why):
            _lut_price("TESSERA_FP8", broken, element_bytes=element_bytes, library=library)


@pytest.mark.parametrize("classes,up,refused", [
    ((9, 9, 9, 9), ("t", "t", "t", "u"), "gate_proj expert 0"),    # one class: up differs in expert 3
    ((4, 4, 9, 9), ("u", "t", "t", "t"), "gate_proj expert 2"),    # the rate-4 class's up differs
    ((4, 4, 9, 9), ("t", "t", "t", "t"), None),
])
def test_the_stack_price_refuses_distinct_gate_up_tables_above_rate_8(classes, up, refused):
    """The stack's price is the one home of the rule: a value stack whose
    gate/up launch holds one table (rates 9..14) is priced only when gate and
    up read one table in the WHOLE stack, as the runtime holds them.  A
    mismatch in a rate-4 class still refuses the rate-9 class, because every
    class launch reads the stack's tables."""
    layouts = [dict(part, rates=(classes[part["expert"]],) * 128)
               for part in _layouts([("t",) * 4, up, ("t",) * 4])]
    price = functools.partial(_lut_price, "TESSERA_BF16", layouts, element_bytes=2, library="value",
                              class_count=len(set(classes)))
    if refused is None:
        assert sum(price()) > 0
        return
    with pytest.raises(ValueError, match=f"{refused}: the gate/up launch at 20-word slots .* "
                                         "gate and up must read one table"):
        price()


def test_a_library_built_before_the_shared_table_layout_is_refused_at_load(monkeypatch):
    """A retained library (``TESSERA_LOAD_BUILT``) built from the source before
    tessera#2560 reads ``[E, 16384]`` tables only; both loaders refuse it by
    name when they load it, not at the first forward."""
    from types import SimpleNamespace

    from tessera.errors import GrammarError

    rf._ext.cache_clear()
    monkeypatch.setattr(rf, "build_library", lambda *args: SimpleNamespace())
    with pytest.raises(GrammarError, match="SHARED_TABLE_LAYOUT=None.*Rebuild"):
        rf._ext("value")
    rf._ext.cache_clear()
    with pytest.raises(GrammarError, match="SHARED_TABLE_LAYOUT=0.*Rebuild"):
        fe._check_library(SimpleNamespace(SHARED_TABLE_LAYOUT=0), 0)
    with pytest.raises(GrammarError, match="was built with BM=None"):
        fe._check_library(SimpleNamespace(SHARED_TABLE_LAYOUT=rf.SHARED_TABLE_LAYOUT), 0)


def _e2m1_bundles(experts=2, rows=512, cols=512, rates=(4,) * 512):
    """A CPU E2M1 stack through the loader's axis (zero weights)."""
    from tessera.compact_prep import WindowLutUnit
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.serving import nvfp4_moe_route
    from window_pack_reference import pack_bitstream

    roles = {"w13": ("gate_proj", "up_proj"), "w2": ("down_proj",)}
    axes = {group: WindowUnitAxis(experts, parts, family="e2m1") for group, parts in roles.items()}
    for group, parts in roles.items():
        for part in parts:
            for expert in range(experts):
                axes[group].put(part, expert, WindowLutUnit(
                    rep=pack_bitstream(torch.zeros((rows // 2, cols), dtype=torch.int64), rates),
                    codes=torch.zeros(1 << 14, dtype=torch.uint8),
                    scale_plane=torch.zeros(rows * cols // 32, dtype=torch.uint8),
                    scale_lut=torch.zeros(16, dtype=torch.uint8), global_scale=1.0, window_bits=14,
                    rows=rows, cols=cols, arity=2, half=16,
                    initial_state=torch.zeros(cols, dtype=torch.int32), row_offset=0))
    classes = [{"start": 0, "end": experts, "q256": {"w13": [512, 512], "w2": [512]}}]
    return nvfp4_moe_route._window_bundles(axes, experts, classes)


def test_mixed_table_shapes_are_one_contract(monkeypatch):
    """The E2M1 admission takes each projection's ``[1 or E, 2^L]`` code table
    on its own, so gate ``[1]``, up ``[E]`` and down ``[1]`` reach the
    constructor; the held-table rule reads the same contract (a ``[1]`` table
    is every expert's row) and refuses any other row count by name."""
    import dataclasses

    from tessera.errors import GrammarError

    monkeypatch.setattr(fe, "fused_routed_e2m1_supported", lambda *_args: None)
    monkeypatch.setattr(fe, "_ext", lambda: None)
    bundles = _e2m1_bundles()
    row = torch.arange(1 << 14, dtype=torch.int32).to(torch.uint8)
    gate, up, down = (dataclasses.replace(b, codes_all=c) for b, c in zip(
        (bundles.gate, bundles.up, bundles.down), (row[None].clone(), torch.stack([row, row.flip(0)]),
                                                   row[None].clone())))
    owner = fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=1.0, gs2=1.0)
    assert [int(b.codes_all.shape[0]) for b in (owner.gate, owner.up, owner.down)] == [1, 2, 1]
    assert owner.down.codes_all is owner.gate.codes_all
    assert torch.equal(owner.up.codes_all, up.codes_all)
    with pytest.raises(GrammarError, match=r"routed table 1 is \[3, 16384\]; the stack of 2 experts"):
        rf.shared_tables([gate.codes_all, torch.zeros(3, 1 << 14, dtype=torch.uint8), down.codes_all], 2)
    with pytest.raises(GrammarError, match=r"routed table 1 is \[1, 8\]; the stack of 2 experts"):
        rf.shared_tables([gate.codes_all, torch.zeros(1, 8, dtype=torch.uint8), down.codes_all], 2)


def test_mixed_shape_aliased_table_is_cloned_off_parent_storage(monkeypatch):
    """When gate is a ``[1, 2^L]`` view into a distinct ``[E, 2^L]`` up table
    (``up[:1]``), the held gate table must not alias up's storage: the native
    gate/up launch refuses equal pointers at different shapes and keeping the
    view would pin up's backing allocation."""
    import dataclasses

    monkeypatch.setattr(fe, "fused_routed_e2m1_supported", lambda *_args: None)
    monkeypatch.setattr(fe, "_ext", lambda: None)
    bundles = _e2m1_bundles()
    row = torch.arange(1 << 14, dtype=torch.int32).to(torch.uint8)
    up_codes = torch.stack([row, row.flip(0)])
    gate_codes = up_codes[:1]
    assert gate_codes.data_ptr() == up_codes.data_ptr()
    gate, up, down = (dataclasses.replace(b, codes_all=c) for b, c in zip(
        (bundles.gate, bundles.up, bundles.down), (gate_codes, up_codes, row[None].clone())))
    owner = fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, gs13=1.0, gs2=1.0)
    assert [int(b.codes_all.shape[0]) for b in (owner.gate, owner.up, owner.down)] == [1, 2, 1]
    assert owner.gate.codes_all.data_ptr() != owner.up.codes_all.data_ptr()
    assert owner.gate.codes_all.untyped_storage().nbytes() == owner.gate.codes_all.nbytes
    assert owner.down.codes_all is owner.gate.codes_all
    assert torch.equal(owner.gate.codes_all, up_codes[:1])
    assert torch.equal(owner.up.codes_all, up_codes)
