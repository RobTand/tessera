"""RDNA routed decode tables held once (tessera#2560 on the RDNA register-direct lane).

The RDNA table plans decide which tables a routed stack holds.
the dispatcher packs ``w13`` and ``w2`` by it, the gate/up launch then holds one LDS
table where gate and up share one, and the exporter prices the stack by it over each
layout's ``table_sha256``.  The CPU tests pin the packed banks, the decoded weights and
the price; the live tests (skipped without a ROCm RDNA device) hold the shared stack to
the per-expert one bit for bit.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from _rdna_units import channel_unit, live_rdna, lut_unit, table_sha256
from tessera import rdna_regdirect, rdna_regdirect_bf16
from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_T2, REGDIRECT_LIBRARY
from tessera.rdna_fragment_wire import decode_rdna_fragment
from tessera.rdna_fragment_wire_a4 import decode_a4_fragment, repack_a4_stack
from tessera.resident_pricing import RDNA_PRICING_PLATFORMS, rdna_routed_stack_resident_bytes
from tessera.serving import rdna_a4_dispatch as rd_a4
from tessera.serving import rdna_target
from tessera.serving import rdna_window_dispatch as rd_win

EXPERTS, SIZE = 3, 1 << 14
RATES = (3,) * 16 + (5,) * 16 + (4,) * 16 + (2,) * 16
CONFIGS = {  # family, two_term, published family, activation contract
    "bf16": ("value", False, "TESSERA_BF16", BF16_ACTIVATION_CONTRACT),
    "fp8_t1": ("e4m3", False, "TESSERA_FP8", "fp8_per_token_dynamic"),
    "fp8_t2": ("e4m3", True, "TESSERA_FP8", FP8_T2),
    "nvfp4_t1": ("e2m1", False, "TESSERA_NVFP4", "e2m1_group16_ue4m3_static"),
}
#: (gate, up, down) table per expert, and the banks the stack holds: (w13 experts, w13 tables
#: per expert, w2 experts, w2 reads the w13 bank).  "A" is "a" with one bit flipped: the sign
#: of its first entry's zero on BF16 and E4M3 (equal as numbers, different bytes), the low bit
#: of a code on E2M1.
PATTERNS = {
    "all_same": (("aaa", "aaa", "aaa"), (1, 1, 1, True)),
    "down_differs": (("aaa", "aaa", "bbb"), (1, 1, 1, False)),
    "up_differs": (("aaa", "bbb", "aaa"), (1, 2, 1, False)),
    "gate_differs": (("bba", "aaa", "aaa"), (3, 2, 1, False)),
    "per_expert_shared": (("abc", "abc", "abc"), (3, 1, 3, True)),
    "all_distinct": (("abc", "def", "ghi"), (3, 2, 3, False)),
    "down_one_bit": (("aaa", "aaa", "aaA"), (1, 1, 3, False)),
}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _tables(family, symbols, size=SIZE):
    """Seeded finite decode tables that open with special values: +0, -0 and a large finite
    pair (BF16 +-65280; E4M3 +-448, its extrema).  Each E4M3FN NaN byte (0x7F, 0xFF) becomes
    the extremum beside it."""
    gen = torch.Generator().manual_seed(7)
    tables = {}
    for symbol in sorted(set(symbols) - {"A"}):
        if family == "value":
            table = (torch.randn(size, generator=gen) * 0.25).bfloat16()
            table[:4] = torch.tensor([0.0, -0.0, 65280.0, -65280.0])
        else:
            table = torch.randint(0, 256, (size,), generator=gen, dtype=torch.uint8)
        if family == "e4m3":
            table[(table & 0x7F) == 0x7F] -= 1
            table[:4] = torch.tensor([0x00, 0x80, 0x7E, 0xFE], dtype=torch.uint8)
            assert torch.isfinite(table.view(torch.float8_e4m3fn).float()).all()
        tables[symbol] = table
    if "A" in symbols:
        tables["A"] = tables["a"].clone()
        tables["A"].view(torch.uint8)[1 if family == "value" else 0] ^= 0x01 if family == "e2m1" else 0x80
    return tables


def _unit(family, table, *, rows, cols, seed, device):
    rates = RATES * (cols // len(RATES))
    if family == "e2m1":
        return replace(lut_unit(rows, cols, rates=rates, seed=seed, device=device), codes=table.to(device))
    unit = channel_unit(rows, cols, family=family, rates=rates, seed=seed, device=device)
    return replace(unit, **{"table" if family == "value" else "codes_of_state": table.to(device)})


def _units(family, pattern, *, hidden=64, inter=64, device=torch.device("cpu")):
    keys = PATTERNS[pattern][0]
    tables = _tables(family, "".join(keys))
    shapes = ((inter, hidden), (inter, hidden), (hidden, inter))
    return [[_unit(family, tables[symbol], rows=rows, cols=cols, seed=10 * p + e, device=device)
             for e, symbol in enumerate(row)] for p, (row, (rows, cols)) in enumerate(zip(keys, shapes))]


def _owner(config, units, device):
    family, two_term = CONFIGS[config][:2]
    warm = (lambda *_: None) if device.type == "cpu" else None   # a live device loads its extensions
    if family == "e2m1":
        return rd_a4.prepare_rdna_a4_moe_from_units(*units, device=device, gs13=1.25, gs2=0.75, warm=warm)
    return rd_win.prepare_rdna_window_moe_from_units(*units, family=family, device=device, two_term=two_term,
                                                     warm=warm)


def _per_expert_stacks(family, units, device):
    """The layout before tessera#2560: one table per expert and projection."""
    gate, up, down = units
    if family == "e2m1":
        return repack_a4_stack(list(zip(gate, up)), device=device), repack_a4_stack([(u,) for u in down], device=device)
    repack = rdna_regdirect_bf16.repack_bf16_stack if family == "value" else rdna_regdirect.repack_e4m3_stack
    return repack(list(zip(gate, up)), device=device), repack(list(down), device=device)


def _decoded(family, stack):
    if family == "e2m1":
        return decode_a4_fragment(stack)
    if family == "value":
        return rdna_regdirect_bf16.dump(stack).view(torch.int16)
    return decode_rdna_fragment(stack.wire, stack.tables)


def _layouts(units):
    return [{"expert": e, "group": "w2" if role == "down_proj" else "w13", "projection": role,
             "rows": u.rows, "cols": u.cols, "rates": tuple(u.rep.rates), "window_bits": u.window_bits,
             "table_sha256": table_sha256(u)}
            for role, row in zip(("gate_proj", "up_proj", "down_proj"), units) for e, u in enumerate(row)]


@pytest.fixture
def cpu_rdna(monkeypatch):
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, context="": "gfx1201")


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("config", CONFIGS)
def test_routed_stack_holds_each_table_once_and_is_priced_so(cpu_rdna, config, pattern):
    """The banks are the plan's, w2 reads the w13 tensor exactly when the plan says so, the
    decoded weights are those of the per-expert layout, and the price is the owner's bytes."""
    family, _, published, contract = CONFIGS[config]
    et13, pt13, et2, shared = PATTERNS[pattern][1]
    if family == "e2m1":
        if pattern == "gate_differs":
            et13 = 2
        if pattern == "down_one_bit":
            et2 = 2
    units = _units(family, pattern)
    owner = _owner(config, units, torch.device("cpu"))
    assert tuple(owner.w13.tables.shape) == (et13, pt13, SIZE)
    assert tuple(owner.w2.tables.shape) == (et13 if shared else et2, 1, SIZE)
    assert (owner.w2.tables is owner.w13.tables) == shared
    storages = {t.untyped_storage().data_ptr() for t in (owner.w13.tables, owner.w2.tables)}
    assert len(storages) == 2 - shared
    field = {"e2m1": "codes", "value": "table"}.get(family, "codes_of_state")
    callers = {getattr(u, field).untyped_storage().data_ptr() for row in units for u in row}
    assert storages.isdisjoint(callers), "a bank aliases a caller's table (#2592)"
    for served, reference in zip((owner.w13, owner.w2), _per_expert_stacks(family, units, torch.device("cpu"))):
        assert torch.equal(_decoded(family, served), _decoded(family, reference))
    from tessera.table_plan import rdna_routed_table_plan, rdna_table_bank_plan

    for platform in sorted(RDNA_PRICING_PLATFORMS):
        assert rdna_routed_stack_resident_bytes(
            published, EXPERTS, _layouts(units), backend=platform, activation_contract=contract,
            table_plan=rdna_table_bank_plan if family == "e2m1" else rdna_routed_table_plan,
        ) == (owner.resident_bytes(), 0 if family == "e2m1" else 4 * EXPERTS)


def test_e4m3_shares_by_the_composed_bytes_not_the_codes(cpu_rdna):
    """Two units whose codes differ but whose ``native[codes]`` bytes agree serve one table."""
    gate, up, down = _units("e4m3", "all_same")
    shift = torch.arange(256, dtype=torch.uint8).roll(-1)               # shift[c] == c + 1 (mod 256)
    up = [replace(u, native=shift, codes_of_state=u.codes_of_state - 1) for u in up]
    owner = _owner("fp8_t1", (gate, up, down), torch.device("cpu"))
    assert tuple(owner.w13.tables.shape) == (1, 1, SIZE) and owner.w2.tables is owner.w13.tables


def test_unequal_window_bits_never_share(cpu_rdna):
    """gate/up at L = 13 and down at L = 14 hold tables of different lengths: two banks."""
    table = _tables("e4m3", "a", 1 << 13)["a"]
    gate, up = ([replace(channel_unit(64, 64, family="e4m3", rates=RATES, window_bits=13, seed=e), codes_of_state=table)
                 for e in range(EXPERTS)] for _ in range(2))
    down = [replace(channel_unit(64, 64, family="e4m3", rates=RATES, seed=e), codes_of_state=table.repeat(2))
            for e in range(EXPERTS)]
    owner = _owner("fp8_t1", (gate, up, down), torch.device("cpu"))
    assert tuple(owner.w13.tables.shape) == (1, 1, 1 << 13) and tuple(owner.w2.tables.shape) == (1, 1, SIZE)
    from tessera.table_plan import rdna_routed_table_plan

    assert rdna_routed_stack_resident_bytes("TESSERA_FP8", EXPERTS, _layouts((gate, up, down)), backend="gfx1201",
                                            table_plan=rdna_routed_table_plan) == (owner.resident_bytes(), 4 * EXPERTS)


def test_e4m3_test_tables_are_finite():
    """The seeded E4M3 tables hold no NaN byte, so a bit-for-bit comparison compares numbers."""
    for table in _tables("e4m3", "abcdefghiA").values():
        assert torch.isfinite(table.view(torch.float8_e4m3fn).float()).all()


def test_rdna_routed_price_refuses_windows_no_owner_holds():
    """Gate and up of one expert read one window width, an RDNA window is 10..14 bits, and w2
    cannot read the w13 tables when the two widths differ."""
    from tessera.table_plan import rdna_routed_table_plan

    def price(bits, key=lambda e, role: _sha(f"{e}.{role}")):
        layouts = [{"expert": e, "group": "w2" if role == "down_proj" else "w13", "projection": role, "rows": 64,
                    "cols": 64, "rates": RATES, "window_bits": width, "table_sha256": key(e, role)}
                   for e in range(2) for role, width in zip(("gate_proj", "up_proj", "down_proj"), bits)]
        return sum(rdna_routed_stack_resident_bytes("TESSERA_FP8", 2, layouts, backend="gfx1201",
                                                    table_plan=rdna_routed_table_plan))

    assert price((13, 13, 14)) == price((14, 14, 14)) - 2 * 2 * ((1 << 14) - (1 << 13))   # 2 x 2 w13 tables
    with pytest.raises(ValueError, match="gate_proj and up_proj must share"):
        price((13, 14, 14))
    with pytest.raises(ValueError, match="window_bits must be in 10..14"):
        price((9, 9, 14))
    with pytest.raises(ValueError, match="cannot read the w13 tables"):
        price((13, 13, 14), key=lambda e, role: _sha("one table"))


_LDS = r"""
#include "rdna_regdirect_bf16.cuh"
#include "rdna_regdirect.cuh"
#include "rdna_regdirect_a4.cuh"
#include <cstdio>
#include <initializer_list>
int main() {
    using namespace tessera::rdna;
    auto row = [](const char* family, const char* arch, int nt, int mt, int bytes) {
        std::printf("%s %s %d %d %d %d\n", family, arch, nt, mt, bytes, blocks_per_wgp(1 << 20, 65536, bytes));
    };
    for (int nt = 1; nt <= 2; ++nt) {
        for (const char* arch : {"gfx1151", "gfx1201"}) {
            row("value", arch, nt, 0, regdirect_bf16::table_bytes(14, nt));
            row("e4m3", arch, nt, 0, regdirect::lds_bytes(14, nt, arch[5] == '5', false));
            for (int mt : {1, 2, 4}) row("e2m1", arch, nt, mt, int(a4::dynamic_lds_bytes(14, nt, mt, false)));
        }
    }
}
"""


def test_gate_up_launch_holds_one_lds_table_when_gate_and_up_share_one(cpu_rdna, tmp_path):
    """The gate/up launch sizes its LDS from the bank's tables per expert.  Compiled from the
    kernels' own headers: a shared bank halves the table LDS, which raises the LDS cap on
    blocks per WGP (the ALU cap is the device's, and is not measured here)."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    assert compiler, "the LDS test requires a C++ compiler"
    csrc = Path(rdna_regdirect.__file__).with_name("serving") / "csrc"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-I", str(csrc), "-", "-o", str(tmp_path / "lds")],
                   input=_LDS, text=True, check=True)
    launch = {}
    for line in subprocess.check_output([str(tmp_path / "lds")], text=True).splitlines():
        family, arch, nt, mt, nbytes, cap = line.split()
        launch[family, arch, int(nt), int(mt)] = (int(nbytes), int(cap))
    # (family, arch, M tiles): (LDS bytes, LDS cap) for the shared bank, then for gate and up apart.
    want = {("value", arch, 0): ((32768, 4), (65536, 2)) for arch in ("gfx1151", "gfx1201")}
    want.update({("e4m3", "gfx1201", 0): ((16384, 8), (32768, 4)), ("e4m3", "gfx1151", 0): ((32768, 4), (65536, 2))})
    want.update({("e2m1", arch, mt): ((16896, 6) if mt == 4 else (16384, 8), (32768, 4))
                 for arch in ("gfx1151", "gfx1201") for mt in (1, 2, 4)})
    for config in ("bf16", "fp8_t1", "nvfp4_t1"):
        family = CONFIGS[config][0]
        shared, apart = (_owner(config, _units(family, p), torch.device("cpu")).w13.tables.shape[1]
                         for p in ("all_same", "all_distinct"))
        for (name, arch, mt), expected in want.items():
            if name == family:
                assert (launch[family, arch, shared, mt], launch[family, arch, apart, mt]) == expected, (family, arch, mt)


@pytest.mark.parametrize("config", CONFIGS)
def test_qwen4_scale_saving_is_767_tables_per_layer(config):
    """Qwen4-35B-A3B has 256 experts, 40 MoE layers and L = 14.  When every expert and
    projection of a layer serves one table, the exporter prices one table where it priced
    3 * 256.  The saving does not depend on rows or columns.  Whether every table of the
    real checkpoint is equal is not measured here."""
    export = importlib.import_module("tessera.export_serving")
    _, _, published, contract = CONFIGS[config]
    experts, layers = 256, 40

    def price(key):
        layouts = [{"expert": e, "group": "w2" if role == "down_proj" else "w13", "projection": role, "rows": 64,
                    "cols": 64, "rates": RATES, "window_bits": 14, "table_sha256": key(e, role)}
                   for e in range(experts) for role in ("gate_proj", "up_proj", "down_proj")]
        return sum(export.routed_stack_resident_bytes(published, experts, layouts, expert_classes=None,
                                                      native_library=REGDIRECT_LIBRARY if contract == FP8_T2 else None,
                                                      activation_contract=contract,
                                                      backend="gfx1201"))

    saving = layers * (price(lambda e, role: _sha(f"{e}.{role}")) - price(lambda e, role: _sha("one table")))
    element_bytes = 2 if published == "TESSERA_BF16" else 1
    assert saving == layers * (3 * experts - 1) * element_bytes * SIZE
    assert saving == {2: 1_005_322_240, 1: 502_661_120}[element_bytes]   # 958.75 MiB, 479.375 MiB


def test_rdna_routed_price_refuses_a_stack_it_cannot_key():
    """A layout with no ``table_sha256`` or with a key that is not a SHA-256 hex digest, a stack
    without its down projection, and a call without the plan are refused by name: the price
    never guesses which tables are held."""
    export = importlib.import_module("tessera.export_serving")
    layouts = [{"expert": e, "group": "w2" if role == "down_proj" else "w13", "projection": role, "rows": 64,
                "cols": 64, "rates": RATES, "window_bits": 14, "table_sha256": _sha("one table")}
               for e in range(2) for role in ("gate_proj", "up_proj", "down_proj")]

    def price(parts):
        return export.routed_stack_resident_bytes("TESSERA_FP8", 2, parts, expert_classes=None, native_library=None,
                                                  activation_contract="fp8_per_token_dynamic", backend="gfx1201")

    assert price([]) == (0, 0)
    with pytest.raises(ValueError, match="table_sha256"):
        price([{k: v for k, v in part.items() if k != "table_sha256"} for part in layouts])
    with pytest.raises(ValueError, match="down_proj has no table key"):
        price([part for part in layouts if part["group"] == "w13"])
    for key in (None, "", 7, True, b"\x00" * 32, "one table", _sha("one table").upper(), _sha("one table")[:63]):
        with pytest.raises(ValueError, match="table_sha256"):
            price([dict(part, table_sha256=key) for part in layouts])
    with pytest.raises(TypeError, match="table_plan"):
        rdna_routed_stack_resident_bytes("TESSERA_FP8", 2, layouts, backend="gfx1201")


@pytest.mark.parametrize("pattern", ["all_same", "up_differs", "per_expert_shared"])
@pytest.mark.parametrize("config", CONFIGS)
def test_live_shared_tables_serve_the_per_expert_tables_bit_for_bit(config, pattern):
    """The shared stack's launch (one LDS table, one table row for every expert) returns the
    per-expert stack's BF16 output bit for bit (as int16 words, so -0 and NaN are compared by
    their bits), for 1, 16 and 256 tokens at top-2, including nonzero, +0 and -0 inputs."""
    live_rdna()
    from tessera import rdna_regdirect_a4

    device = torch.device("cuda:0")
    family, two_term = CONFIGS[config][:2]
    hidden = inter = 128
    units = _units(family, pattern, hidden=hidden, inter=inter, device=device)
    owner = _owner(config, units, device)
    w13, w2 = _per_expert_stacks(family, units, device)
    if family == "e2m1":
        rdna_regdirect_a4._wire(w13)
        rdna_regdirect_a4._wire(w2)
        reference = rd_a4.ResidentRdnaA4MoE(w13, w2, device=device, experts=EXPERTS, hidden=hidden, inter=inter,
                                            w13_window_bits=14, w2_window_bits=14, gs13=1.25, gs2=0.75)
    else:
        reference = rd_win.ResidentRdnaWindowMoE(w13, w2, family=family, device=device, experts=EXPERTS,
                                                 hidden=hidden, inter=inter, w13_window_bits=14, w2_window_bits=14,
                                                 two_term=two_term)
    assert owner.resident_bytes() < reference.resident_bytes()
    gen = torch.Generator().manual_seed(2560)
    for m in (1, 16, 256):
        x = torch.randn((m, hidden), generator=gen).bfloat16()
        if m >= 2:
            x[0], x[-1] = 0.0, -0.0                                  # a +0 token and a -0 token
        x = x.to(device)
        ids = torch.stack([torch.randperm(EXPERTS, generator=gen)[:2] for _ in range(m)]).int().to(device)
        rw = torch.rand((m, 2), generator=gen).to(device)
        got, want = owner(x, ids, rw, swiglu_limit=7.0), reference(x, ids, rw, swiglu_limit=7.0)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), m
    for sign_zero in (0.0, -0.0):
        x = torch.full((1, hidden), sign_zero, dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
        rw = torch.tensor([[0.6, 0.4]], dtype=torch.float32, device=device)
        got, want = owner(x, ids, rw, swiglu_limit=7.0), reference(x, ids, rw, swiglu_limit=7.0)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), sign_zero


@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_cpu_staging_ignores_default_device(family):
    units = [[replace(u, initial_state=None) for u in row] for row in _units(family, "all_same")]

    def planes():
        for stack in _per_expert_stacks(family, units, torch.device("cpu")):
            wire = getattr(stack, "wire", stack)
            yield from wire.planes()

    expected = list(planes())
    with torch.device("meta"):
        actual = list(planes())
    for got, want in zip(actual, expected, strict=True):
        assert got.device.type == "cpu" and torch.equal(got, want)


@pytest.mark.parametrize("gate, down, slots", [("aba", "baa", [1, 0, 0]), ("abc", "cba", [2, 1, 0])])
def test_a4_shared_bank_maps_down_experts(cpu_rdna, gate, down, slots):
    tables = _tables("e2m1", gate)
    device = torch.device("cpu")
    units = [[_unit("e2m1", tables[k], rows=64, cols=64, seed=i, device=device)
              for i, k in enumerate(keys)] for keys in (gate, gate, down)]
    owner = _owner("nvfp4_t1", units, device)
    assert owner.w2.tables is owner.w13.tables
    assert owner.w2.table_index.tolist() == slots
    assert dict(owner.named_tensors())["w2.table_index"] is owner.w2.table_index
    for wire, ref in zip((owner.w13, owner.w2), _per_expert_stacks("e2m1", units, device)):
        rebuilt = type(wire).from_planes(wire.planes(), wire.rows, wire.window_bits).to(device).tile_rows([0])
        assert torch.equal(decode_a4_fragment(rebuilt), decode_a4_fragment(ref))
    export = importlib.import_module("tessera.export_serving")
    assert export.routed_stack_resident_bytes("TESSERA_NVFP4", EXPERTS, _layouts(units), expert_classes=None,
                                              native_library=None, activation_contract=BF16_ACTIVATION_CONTRACT,
                                              backend="gfx1201") == (owner.resident_bytes(), 0)
