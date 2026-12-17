"""Shared routed decode tables (tessera#2560).

A WINDOW table is a pure function of its generator, so every expert of a
stack, and gate and up, usually read the same bytes.  The routed kernels
take a ``[1, 2^L]`` table that every expert reads (loaded once per CTA) and,
when gate and up pass one tensor, hold one shared-memory table.  These CPU
tests compile the kernel's own layout arithmetic and pin the Python mirror
to it.
"""
from __future__ import annotations

import hashlib
import os
import re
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
struct Params { int slot_words, rows_x, dense_sb_group, gate_up_shared, scale_shift; };
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 0;
std::vector<int> opted, launched;
template <auto...> void routed_fused_kernel() {}
template <auto...> void routed_fused_fp4_kernel() {}
int cudaFuncSetAttribute(void(*)(), int, int bytes) { opted.push_back(bytes); return 0; }
#define C10_CUDA_CHECK(call) (void)(call)
#define C10_CUDA_KERNEL_LAUNCH_CHECK()
int launch_smem_bytes(int, int, int, bool, bool shared = false) { return 90000 - (shared ? 32768 : 0); }
int smem_bytes(int, int, bool shared = false) { return 60000 - (shared ? 16384 : 0); }
// The programmatic dependent launch path (tessera#2734) launches at the same size.
constexpr int THREADS = 384;
struct dim3 { dim3(int = 1) {} };
enum { cudaLaunchAttributeProgrammaticStreamSerialization = 1 };
struct cudaLaunchAttribute { int id; struct { int programmaticStreamSerializationAllowed; } val; };
struct cudaLaunchConfig_t { dim3 gridDim, blockDim; int dynamicSmemBytes; cudaStream_t stream;
                            cudaLaunchAttribute* attrs; int numAttrs; };
template <class... A> int cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void(*)(), A&&...) {
    launched.push_back(c->dynamicSmemBytes); return 0; }
""" + source[ceil_start:source.index("\n}", ceil_start) + 2] + "\n" + launchers + r"""
int main() {
    for (int shared : {1, 0}) launch_variant<false,0,false,false,4,false,64,false>({8, 0, 0, shared}, 1, 0);
    for (int shift : {0, 1, 2, 3, 4}) for (int shared : {1, 0})
        launch_pair<0,false,false,4,false>({8, 0, 0, shared, shift}, 1, 0, false, bool(shared));
    for (int v : opted) std::printf("o%d ", v);
    for (int v : launched) std::printf("l%d ", v);
}
"""
    assert _compile(tmp_path, program, "opt-in").split() == [
        "o90000", "o60000", "o60000", "l57232", "l90000", *(["l43616", "l60000"] * 5)]


# ----------------------------------------------------------------------------- one bank, held once

def _flip(packed, role, expert, family, entry=7):
    """Change one table entry of ``expert`` in ``role``: the bf16 sign bit
    (+0 becomes -0, which a float compare calls equal) or one code byte."""
    bundle = getattr(packed, role)
    if family == "value":
        bundle.table_all.view(torch.int16)[expert, entry] ^= -32768
    else:
        bundle.codes_all[expert, entry] ^= 1


def _served(table, index, experts):
    """The rows a launch reads: ``table[index[e]]``, else ``table[e]``, else the one row."""
    if index is not None:
        return table[index.long()]
    return table.expand(experts, -1) if table.shape[0] == 1 else table


def _row_keys(table):
    return [hashlib.sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest() for row in table]


@pytest.mark.parametrize("family,choice,element_bytes", [("value", None, 2), ("e4m3", "f16", 2),
                                                          ("e4m3", "e4m3", 1)])
@pytest.mark.parametrize("flips,bank_rows", [
    ((), 1),
    ((("down", 2, 7),), 2),
    ((("up", 0, 7),), 2),
    ((("gate", 2, 7), ("up", 2, 7)), 2),                                # gate and up: one index
    ((("gate", 2, 7), ("up", 0, 7), ("up", 1, 7), ("up", 3, 7)), 2),    # gate and up: two indices
    ((("gate", 2, 7), ("up", 1, 9)), 3),                                # disjoint rows
    ((("gate", 1, 7), ("gate", 2, 8), ("gate", 3, 9)), 4),             # consecutive rows: no index
], ids=["one", "down", "up", "gate-up", "crossed", "disjoint", "per-expert"])
@pytest.mark.parametrize("extents", [((0, 4, 768),), ((0, 2, 768), (2, 4, 1024))], ids=["one-class", "two-class"])
def test_tables_are_one_bank_read_by_index_and_priced_as_held(monkeypatch, family, choice, element_bytes,
                                                              flips, bank_rows, extents):
    """tessera#3212: every distinct row is one row of one new bank, which no
    loader table backs; each class reads it by one row, consecutive rows or an
    int32 index; equal views and equal indices are one tensor; a stack table
    exists only where it is the projection's table for every expert; the
    owner holds exactly the bytes ``routed_table_bank_plan`` prices; and each
    launch passes its indices by keyword only when it has one."""
    from types import SimpleNamespace

    from routed_window_classes_support import allow_cpu, descriptors, projection
    from tessera.native_window_moe import PackedWindowMoeBundles
    from tessera.resident_pricing import held_table_bytes
    from tessera.serving.residency import resident_storage_bytes
    from tessera.table_plan import routed_table_bank_plan

    allow_cpu(monkeypatch)
    calls = []
    native = SimpleNamespace(routed_fused_forward=lambda *args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(rf, "_ext", lambda library: native)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(rf, "_sm_count", lambda index: 1)
    if choice is not None:
        monkeypatch.setenv(rf.ENV_E4M3_MMA, choice)
    rates = tuple(rate for start, end, q in extents for rate in (q // 256,) * (end - start))
    packed = PackedWindowMoeBundles(*[projection(rates, family=family) for _ in range(3)], family=family,
                                    expert_classes=descriptors(extents))
    for role, expert, entry in flips:
        _flip(packed, role, expert, family, entry)
    adapter = packed.adapter()
    roles = ("gate", "up", "down")
    composed = {role: rf.compose_table(getattr(packed, role), adapter.library) for role in roles}
    views = [getattr(c, f"table_{r}") for c in adapter.classes for r in roles]
    indices = [i for c in adapter.classes for r in roles if (i := getattr(c, f"table_idx_{r}")) is not None]
    (bank,) = {t.untyped_storage().data_ptr(): t for t in views}.values()
    assert bank.untyped_storage().nbytes() == bank_rows * rf.TABLE_ENTRIES * element_bytes
    loader = {getattr(packed, r).table_all.untyped_storage().data_ptr() for r in roles}
    loader |= {getattr(packed, r).codes_all.untyped_storage().data_ptr() for r in roles}
    assert bank.untyped_storage().data_ptr() not in loader
    assert len({id(t) for t in views}) == len({(t.storage_offset(), t.shape[0]) for t in views})
    assert all(i.dtype == torch.int32 and i.is_contiguous() and i.dim() == 1 for i in indices)
    assert all((a is b) == (a.shape == b.shape and torch.equal(a, b)) for a in indices for b in indices)
    for c in adapter.classes:
        n = c.end - c.start
        for role in roles:
            table, index = getattr(c, f"table_{role}"), getattr(c, f"table_idx_{role}")
            assert table.shape[0] in (1, n) if index is None else table.shape[0] == bank_rows
            assert index is None or index.shape == (n,)
            want = composed[role][c.start:c.end]
            assert torch.equal(_served(table, index, n).view(torch.uint8), want.view(torch.uint8)), role
            assert getattr(c, role).table_all is (table if index is None else None)
    for role in roles:
        stack = getattr(adapter, f"table_{role}")
        if len(set(_row_keys(composed[role]))) == 1:
            assert stack.shape[0] == 1
        assert stack is None or torch.equal(_served(stack, None, 4).view(torch.uint8),
                                            composed[role].view(torch.uint8))
    # Priced == held: the owner's table storages are the plan's bank and indices.
    layouts = [dict(projection=f"{role}_proj", expert=e, table_sha256=key)
               for role in roles for e, key in enumerate(_row_keys(composed[role]))]
    classes = None if len(extents) == 1 else [dict(start=a, end=b) for a, b, _ in extents]
    price = held_table_bytes(layouts, 4, element_bytes=element_bytes, table_plan=routed_table_bank_plan,
                             expert_classes=classes)
    tensors = list(packed.native_owner().named_tensors())
    other = resident_storage_bytes((n, t) for n, t in tensors if "table" not in n.split(".")[-1])
    assert resident_storage_bytes(tensors) - other == price == bank.untyped_storage().nbytes() + sum(
        4 * i.numel() for i in {id(i): i for i in indices}.values())
    # Each launch names its indices by keyword, and only when it has one; down passes no up index.
    ids = torch.arange(4, dtype=torch.int32).view(-1, 1)
    routing = adapter._routing(ids, torch.ones_like(ids).float())
    x = torch.empty(0)
    for mode in (0, 2):
        adapter._launch(mode, x, None, routing, a_row_mode=0, mul_weight=False, limit=float("inf"), out=x)
    assert len(calls) == 2 * len(adapter.classes)
    for args, kw in calls:
        mode = args[0]
        c = next(c for c in adapter.classes if args[4] is getattr(c, "words_down" if mode == 2 else "words_gate"))
        tables = (c.table_down,) * 2 if mode == 2 else (c.table_gate, c.table_up)
        want = (c.table_idx_down, None) if mode == 2 else (c.table_idx_gate, c.table_idx_up)
        assert all(a is b for a, b in zip(args[6:8], tables, strict=True))
        if want[0] is None and want[1] is None:
            assert kw == {}
        else:
            assert kw.keys() == {"table_idx0", "table_idx1"}
            assert kw["table_idx0"] is want[0] and kw["table_idx1"] is want[1]


def _layouts(keys):
    return [{"group": "w2" if p == "down_proj" else "w13", "projection": p, "expert": e, "rows": 128,
             "cols": 128, "rates": (4,) * 128, "window_bits": 14, "table_sha256": hashlib.sha256(key.encode()).hexdigest()}
            for p, row in zip(("gate_proj", "up_proj", "down_proj"), keys) for e, key in enumerate(row)]


@pytest.mark.parametrize("element_bytes", [1, 2])
def test_lut_stack_price_charges_each_held_table_once(element_bytes):
    from tessera.resident_pricing import lut_stack_resident_bytes

    def price(keys):
        return sum(lut_stack_resident_bytes("TESSERA_FP8", 4, _layouts(keys), tile_rows=512,
                                            table_element_bytes=element_bytes, table_plan=rf.routed_table_plan))

    table = element_bytes << 14
    same = ("t",) * 4
    shared = price([same] * 3)
    assert price([same, same, ("t", "t", "u", "t")]) - shared == 4 * table
    assert price([same, ("u",) * 4, same]) - shared == table
    assert price([tuple("abcd"), tuple("efgh"), tuple("ijkl")]) - shared == 11 * table
    # The CUDA LUT bank (tessera#3212): each distinct row once, plus each held int32 index.
    bank = sum(lut_stack_resident_bytes("TESSERA_FP8", 4, _layouts([same, same, ("t", "t", "u", "t")]),
                                        tile_rows=512, table_element_bytes=element_bytes,
                                        table_plan=rf.routed_table_bank_plan))
    assert bank - shared == table + 4 * 4
    with pytest.raises(ValueError, match="table_sha256"):
        lut_stack_resident_bytes("TESSERA_FP8", 4, [{k: v for k, v in part.items() if k != "table_sha256"}
                                                    for part in _layouts([same] * 3)],
                                 tile_rows=512, table_element_bytes=element_bytes,
                                 table_plan=rf.routed_table_plan)
    layouts = _layouts([same] * 3)
    for broken, why in ((layouts[1:], r"gate_proj has no table key for expert\(s\) \[0\]"),
                        (layouts[:8], r"down_proj has no table key for expert\(s\) \[0, 1, 2, 3\]"),
                        (layouts + [layouts[5]], "up_proj expert 1 is priced twice"),
                        (layouts + [dict(layouts[9], expert=4)], "down_proj expert 4 is outside 0..3"),
                        (layouts + [dict(layouts[0], projection="gate_up_proj")], "'gate_up_proj' is not one of")):
        with pytest.raises(ValueError, match=why):
            lut_stack_resident_bytes("TESSERA_FP8", 4, broken, tile_rows=512,
                                     table_element_bytes=element_bytes, table_plan=rf.routed_table_plan)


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
    # A LUT library built before tessera#3212 takes no table indices.
    monkeypatch.setattr(rf, "build_library", lambda *args: SimpleNamespace(SHARED_TABLE_LAYOUT=rf.SHARED_TABLE_LAYOUT))
    with pytest.raises(GrammarError, match="INDEXED_TABLE_LAYOUT=None.*Rebuild"):
        rf._ext("value")
    rf._ext.cache_clear()
    with pytest.raises(GrammarError, match="SHARED_TABLE_LAYOUT=0.*Rebuild"):
        fe._check_library(SimpleNamespace(SHARED_TABLE_LAYOUT=0), 0)
    with pytest.raises(GrammarError, match="was built with BM=None"):
        fe._check_library(SimpleNamespace(SHARED_TABLE_LAYOUT=rf.SHARED_TABLE_LAYOUT), 0)


def test_a_library_built_before_the_routed_pdl_flag_is_refused_at_load():
    """A retained library built before tessera#2734 takes no programmatic-dependent-launch
    flag, so its first routed forward would fail on the extra argument; it is refused by
    name when it loads."""
    from types import SimpleNamespace

    from tessera.errors import GrammarError

    current = dict(fe.library_abi(0), SHARED_TABLE_LAYOUT=rf.SHARED_TABLE_LAYOUT)
    fe._check_library(SimpleNamespace(**current), 0)          # the current library loads
    before = {k: v for k, v in current.items() if k != "ROUTED_PDL"}
    with pytest.raises(GrammarError, match="ROUTED_PDL=None.*Rebuild"):
        fe._check_library(SimpleNamespace(**before), 0)


def test_two_term_scales_are_resolved_once_when_the_owner_is_built(monkeypatch):
    """A lazily negated weight global is materialized once, when the owner is built, so no
    resolve kernel precedes a launch of the class chain (tessera#2734): every launch reads
    the owner's own resolved scale."""
    import dataclasses

    seen = []

    class Recorder:
        def routed_fused_forward_fp4_t2(self, *args):
            seen.append(args)

    monkeypatch.setattr(fe, "fused_routed_e2m1_supported", lambda *_args: None)
    monkeypatch.setattr(fe, "_ext", lambda: Recorder())
    monkeypatch.setattr(fe, "_sm_count", lambda index: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    bundles = _e2m1_bundles()
    lazy = [dataclasses.replace(b, global_all=(-b.global_all)._neg_view()) for b in (bundles.gate, bundles.up, bundles.down)]
    assert all(b.global_all.is_neg() for b in lazy)
    owner = fe.FusedRoutedE2M1MoE.from_bundles(*lazy, two_term_act=True)
    assert not any(b.global_all.is_neg() for b in (owner.gate, owner.up, owner.down))
    assert torch.equal(owner.gate.global_all, bundles.gate.global_all)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    routing = rf._routing_tables(ids, torch.full(ids.shape, 0.5), 2, torch.device("cpu"), (fe.BM_T2,))
    out = torch.empty(0)
    for mode in (0, 2):
        owner._launch(mode, out, out, routing, a_row_mode=0, mul_weight=False, limit=float("inf"), out=out,
                      globals_=out, counters=None)
    (c,) = owner.classes
    assert [(call[15] is p.scale, call[16] is p.scale) for call, p in zip(seen, (c.gate, c.down))] == [
        (True, False), (True, True)]
    assert seen[0][16] is c.up.scale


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


def test_gate_up_cannot_write_counters_into_down_weights(monkeypatch):
    from tessera.errors import GrammarError

    monkeypatch.setattr(fe, "fused_routed_e2m1_supported", lambda *_: None)
    monkeypatch.setattr(fe, "_ext", lambda *a, **kw: None)
    monkeypatch.setattr(fe, "quantize_t2", lambda x: pytest.fail("started gate/up before checking down"))
    bundles = _e2m1_bundles()
    owner = fe.FusedRoutedE2M1MoE.from_bundles(bundles.gate, bundles.up, bundles.down, two_term_act=True)
    words = owner.classes[0].down.words
    before = words.clone()
    with pytest.raises(GrammarError, match="counters overlaps .*down.words"):
        owner(torch.ones(1, 512, dtype=torch.bfloat16), torch.zeros(1, 1, dtype=torch.int32),
              torch.ones(1, 1), counters=words.reshape(-1).view(torch.int64)[:4])
    assert torch.equal(words, before)


# ----------------------------------------------------------------------------- the indexed bank in the kernel source

_HOST_STUBS = r"""
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#define __host__
#define __device__
#define __forceinline__
struct Trap {};
[[noreturn]] void __trap() { throw Trap{}; }
struct { unsigned x = 1; } gridDim;
namespace torch {
enum ScalarType { kInt16, kUInt8, kInt32, kFloat };
struct Tensor {
    std::vector<int64_t> shape;
    ScalarType dtype = kInt16;
    uintptr_t ptr = 4096;
    bool cuda = true, contiguous = true;
    int64_t dim() const { return (int64_t)shape.size(); }
    int64_t size(int64_t i) const { return shape[i]; }
    ScalarType scalar_type() const { return dtype; }
    bool is_contiguous() const { return contiguous; }
    bool is_cuda() const { return cuda; }
    void* data_ptr() const { return reinterpret_cast<void*>(ptr); }
    template <class T> T* data_ptr() const { return reinterpret_cast<T*>(ptr); }
};
}
namespace c10 { using ScalarType = torch::ScalarType; }
template <class... A> std::string cat(const A&... a) { std::ostringstream o; (o << ... << a); return o.str(); }
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error(cat(__VA_ARGS__)); } while (0)
"""


def _body(source, head):
    """``head`` through the brace that closes the first block after it."""
    start = source.index(head)
    end, depth = source.index("{", start) + 1, 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def _params_program(source):
    """The stubs, then the kernel's constants and ``Params`` inside its anonymous namespace."""
    roles = source.index("constexpr int MAX_ROLES = 8;")
    return (_HOST_STUBS + source[source.index("namespace {"):source.index("// Runtime shape rule shared")]
            + source[roles:source.index("\n};\n", source.index("struct Params {", roles)) + 4])


def test_the_producer_reloads_a_table_only_when_its_row_moves(tmp_path):
    """tessera#3212: the producer's table block, compiled from the kernel source.
    An indexed table reloads only when the expert's row changes, and gate and up
    reload apart unless they share; the expert's own row and the one row keep
    their old reloads; a MULTI dense launch reloads on each role change and reads
    no row bound; an out-of-range row traps before any copy, as does a launch
    whose ``table_rows0`` is 0, so every ``Params`` site sets its rows."""
    source = SOURCE.read_text()
    kernel = source[source.index("__global__ void __launch_bounds__(THREADS, 1) routed_fused_kernel"):]
    assert "int last_t0 = -1, last_t1 = -1;" in kernel[:kernel.index("for (;;)")]
    block = _body(kernel, "// Load each table on this CTA's first item")
    block = block[block.index("{"):]
    program = _params_program(source) + r"""
TabT rows[8 * TABLE_ENTRIES], smem[2 * TABLE_ENTRIES];
std::string loads;
void cp_async16(void* dst, const void* src) {
    const long at = static_cast<TabT*>(dst) - smem;
    if (at % TABLE_ENTRIES) return;   // the first copy of a table names it: "slot:row"
    loads += cat(loads.empty() ? "" : " ", at / TABLE_ENTRIES, ":", (static_cast<const TabT*>(src) - rows) / TABLE_ENTRIES);
}
template <int MODE, bool MULTI>
std::string producer(const Params& p, std::initializer_list<int> items) {
    loads.clear();
    TabT* tab = smem;
    constexpr int T1_OFF = TABLE_ENTRIES;
    const int tid = 0;
    int last_t0 = -1, last_t1 = -1;
    try {
        for (int e : items) """ + block + r"""
    } catch (Trap) { loads += loads.empty() ? "trap" : " trap"; }
    return loads;
}
}
int main() {
    const int32_t i0[] = {0, 0, 1, 1, 0}, i1[] = {1, 1, 1, 0, 0}, bad[] = {0, 2}, neg[] = {-1};
    Params p{};
    p.table0 = p.table1 = rows + 2 * TABLE_ENTRIES;
    p.table_stride0 = p.table_stride1 = TABLE_ENTRIES;
    p.table_idx0 = i0; p.table_idx1 = i1; p.table_rows0 = p.table_rows1 = 2;
    std::printf("%s\n", producer<0, false>(p, {0, 1, 2, 3, 4}).c_str());
    std::printf("%s\n", producer<2, false>(p, {0, 1, 2, 3, 4}).c_str());
    p.table_idx1 = i0; p.gate_up_shared = 1;
    std::printf("%s\n", producer<1, false>(p, {0, 1, 2, 3, 4}).c_str());
    p.gate_up_shared = 0; p.table_idx1 = bad;
    std::printf("%s\n", producer<0, false>(p, {0, 1}).c_str());
    p.table_idx0 = bad;
    std::printf("%s\n", producer<2, false>(p, {0, 1}).c_str());
    p.table_idx0 = neg;
    std::printf("%s\n", producer<2, false>(p, {0}).c_str());
    Params q{};
    q.table0 = rows; q.table1 = rows + 4 * TABLE_ENTRIES;
    q.table_stride0 = q.table_stride1 = TABLE_ENTRIES; q.table_rows0 = q.table_rows1 = 4;
    std::printf("%s\n", producer<0, false>(q, {0, 0, 1, 1, 3}).c_str());
    q.table_stride0 = q.table_stride1 = 0; q.table_rows0 = q.table_rows1 = 1;
    std::printf("%s\n", producer<0, false>(q, {0, 1, 2}).c_str());
    q.table_rows0 = 0;
    std::printf("%s\n", producer<2, false>(q, {0}).c_str());
    Params m{};
    m.table_rows0 = 1;
    for (int r = 0; r < 3; ++r) m.roles.table[r] = rows + (4 + r) * TABLE_ENTRIES;
    std::printf("%s\n", producer<2, true>(m, {0, 0, 1, 2, 2, 0}).c_str());
}
"""
    for defines in ([], ["-DTESSERA_ROUTED_FUSED_FP8=1", "-DTESSERA_ROUTED_FUSED_MMA8=1",
                         f"-DTESSERA_ROUTED_FUSED_MMA8_A_RING={rf.MMA8_A_RING}"]):
        assert _compile(tmp_path, program, "producer", "-DTESSERA_ROUTED_FUSED_FP8=0", *defines).splitlines() == [
            "0:2 1:3 0:3 1:2 0:2",      # gate and up each reload when their own row moves
            "0:2 0:3 0:2",              # down reads table0 only
            "0:2 0:3 0:2",              # shared: one table, one index
            "0:2 1:2 trap",             # up's second row is past its table
            "0:2 trap",
            "trap",
            "0:0 1:4 0:1 1:5 0:3 1:7",  # one row per expert: reload at each expert change
            "0:0 1:4",                  # the one row: loaded once
            "trap",                     # a launch that leaves table_rows0 at 0
            "0:4 0:5 0:6 0:4"]          # MULTI: each role change, no row bound
    sites = [m.start() for m in re.finditer(r"(?<!::)Params p\{\};", source)]
    assert len(sites) >= 2
    for site in sites:
        body = source[site:source.index("\n}\n", site)]
        assert "set_tables(p," in body or "p.table_rows0 = 1;" in body, source[site - 200:site]


def test_the_host_checks_an_indexed_bank_and_shares_only_equal_reads(tmp_path):
    """tessera#3212: ``check_table`` and ``set_tables``, compiled from the kernel
    source.  A bank may hold more rows than the class has experts; two views of
    one bank are two tables; gate and up share only the same rows by the same
    index; down takes no up index; each malformed table or index is refused by name."""
    source = SOURCE.read_text()
    claim = source.index("constexpr int64_t CLAIM_MAX")
    program = (_params_program(source) + source[claim:source.index("\n", claim)] + "\n"
               + _body(source, "void check_alignment(") + "\n"
               + source[source.index("const int32_t* i32_ptr("):source.index("const float* f32_ptr(")]
               + source[source.index("constexpr c10::ScalarType TABLE_DTYPE"):
                        source.index("// The host checks each run and descriptor table")] + r"""
using T = torch::Tensor;
std::string run(bool two, const T& t0, const T& t1, const TableIndex& i0, const TableIndex& i1) {
    Params p{};
    try {
        set_tables(p, two, 4, t0, t1, i0, i1);
    } catch (const std::exception& e) {
        return e.what();
    }
    return cat("stride ", p.table_stride0, ",", p.table_stride1, " rows ", p.table_rows0, ",", p.table_rows1,
               " idx ", p.table_idx0 != nullptr, ",", p.table_idx1 != nullptr, " shared ", p.gate_up_shared,
               " t1 ", p.table1 != nullptr);
}
}
int main() {
    const int64_t TE = TABLE_ENTRIES;
    const T first{{1, TE}}, bank{{2, TE}}, whole{{4, TE}}, idx{{4}, torch::kInt32, 65536}, other{{4}, torch::kInt32, 65552};
    const std::string lines[] = {
        run(true, first, bank, std::nullopt, idx),
        run(true, bank, bank, idx, idx),
        run(true, bank, bank, idx, other),
        run(true, whole, whole, std::nullopt, std::nullopt),
        run(true, whole, first, std::nullopt, std::nullopt),
        run(false, bank, bank, idx, std::nullopt),
        run(false, bank, bank, idx, idx),
        run(true, T{{3, TE}}, first, std::nullopt, std::nullopt),
        run(true, T{{5, TE}}, first, idx, std::nullopt),
        run(true, T{{0, TE}}, first, idx, std::nullopt),
        run(true, bank, first, T{{4}, torch::kFloat, 65536}, std::nullopt),
        run(true, bank, first, T{{3}, torch::kInt32, 65536}, std::nullopt),
        run(true, bank, first, T{{4}, torch::kInt32, 65536, false}, std::nullopt),
        run(true, bank, first, T{{4}, torch::kInt32, 65538}, std::nullopt),
        run(true, T{{1, TE}, torch::kInt16, 4104}, first, std::nullopt, std::nullopt),
        run(true, first, bank, std::nullopt, T{{4}, torch::kInt32, 65536, true, false})};
    for (const auto& line : lines) std::printf("%s\n", line.c_str());
}
""")
    assert _compile(tmp_path, program, "tables", "-DTESSERA_ROUTED_FUSED_FP8=0").splitlines() == [
        "stride 0,16384 rows 1,2 idx 0,1 shared 0 t1 1",       # bank[0:1] and bank[0:2]: two tables
        "stride 16384,16384 rows 2,2 idx 1,1 shared 1 t1 1",
        "stride 16384,16384 rows 2,2 idx 1,1 shared 0 t1 1",
        "stride 16384,16384 rows 4,4 idx 0,0 shared 1 t1 1",
        "stride 16384,0 rows 4,1 idx 0,0 shared 0 t1 1",       # one storage at two shapes: two tables
        "stride 16384,0 rows 2,0 idx 1,0 shared 0 t1 0",
        "table_idx1 requires gate/up mode",
        "table0 must be int16 [1 or E, 16384]",
        "stride 16384,0 rows 5,1 idx 1,0 shared 0 t1 1",       # a stack bank wider than the class
        "table0 must be int16 [U, 16384], 1 <= U < 2^31",
        "table_idx0 must be a contiguous int32 [E] CUDA tensor",
        "table_idx0 must be a contiguous int32 [E] CUDA tensor",
        "table_idx0 must be a contiguous int32 [E] CUDA tensor",
        "table_idx0 must be 4-byte aligned",
        "table0 must be 16-byte aligned",
        "table_idx1 must be a contiguous int32 [E] CUDA tensor"]


def test_the_routed_bindings_take_table_indices_by_keyword_after_the_old_arguments(tmp_path):
    """tessera#3212: ``bind_routed``, compiled from the kernel source over a
    pybind11 stand-in, keeps every existing positional argument (and MX's
    ``scale_shift``) and adds ``table_idx0``/``table_idx1`` with None defaults;
    every routed entry is bound through it."""
    source = SOURCE.read_text()
    entries = [line.strip() for line in source.splitlines() if "&routed_fused_forward<" in line]
    assert entries and all(line.startswith("bind_routed<") for line in entries)
    program = r"""
#include <cstdint>
#include <cstdio>
#include <optional>
#include <type_traits>
#include <utility>
namespace torch { struct Tensor { int id; }; }
using TableIndex = std::optional<torch::Tensor>;
namespace pybind11 {
struct none {};
struct arg_v { const char* name; };
struct arg {
    const char* name = "_";
    arg() = default;
    explicit arg(const char* n) : name(n) {}
    arg_v operator=(none) const { return {name}; }
};
void show(const arg& a) { std::printf(" %s", a.name); }
void show(const arg_v& a) { std::printf(" %s=None", a.name); }
struct module_ {
    template <class F, class... Extra> void def(const char* name, F f, const Extra&... extra) {
        std::printf("%s:", name);
        (show(extra), ...);
        std::printf(" |");
        if constexpr (std::is_invocable_v<F, int, int, int64_t, TableIndex, TableIndex>) f(10, 20, 3, torch::Tensor{7}, std::nullopt);
        else f(10, 20, torch::Tensor{7}, std::nullopt);
        std::printf("\n");
    }
};
}
void entry(int64_t shift, TableIndex idx0, TableIndex idx1, int a, int b) {
    std::printf(" shift=%lld idx0=%d idx1=%d a=%d b=%d", (long long)shift, idx0 ? idx0->id : -1, idx1 ? idx1->id : -1, a, b);
}
""" + _body(source, "template<bool MX, typename... Args>\nvoid bind_routed(") + r"""
int main() {
    pybind11::module_ m;
    bind_routed<false>(m, "channel", &entry);
    bind_routed<true>(m, "mx", &entry);
}
"""
    assert _compile(tmp_path, program, "bind").splitlines() == [
        "channel: _ _ table_idx0=None table_idx1=None | shift=-1 idx0=7 idx1=-1 a=10 b=20",
        "mx: _ _ scale_shift table_idx0=None table_idx1=None | shift=3 idx0=7 idx1=-1 a=10 b=20"]
