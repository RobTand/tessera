"""Qwen4 rung ladder on RDNA register-direct: wide BF16 rates, fractional rungs, mixed roles and strata.

Every expected value comes from the window recurrence on original-order codes,
``state[n] = ((state[n - 1] << rate) | code[n]) & (2**L - 1)``, computed here and
never from the packer or decoder under test.  Byte prices are checked against
the allocations the serving owners actually hold.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tessera.errors import GrammarError  # noqa: E402
from tessera.grammar import bresenham_rate_schedule, root_from_q256  # noqa: E402
from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_T2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

#: Half rungs between the integer rates of E4M3 and BF16 (rates 2/3 .. 7/8).
FRACTIONAL = (640, 896, 1152, 1408, 1664, 1920)
#: BF16 dense rungs above rate 8 (rates 9..14) and half rungs among them.
WIDE = (2304, 2560, 2816, 3072, 3328, 3584)
WIDE_FRACTIONAL = (2432, 3200)
FAMILIES = {"value": "TESSERA_BF16", "e4m3": "TESSERA_FP8"}
CONTRACT = {("value", False): BF16_ACTIVATION_CONTRACT, ("e4m3", False): "fp8_per_token_dynamic",
            ("e4m3", True): FP8_T2}


def schedule(q256, cols):
    return bresenham_rate_schedule(root_from_q256(q256), cols, cap=None)


def channel_unit(rows, rates, *, family, window_bits=14, start=False, seed=0, device="cpu"):
    """A compact BF16/E4M3 unit and the original-order codes and start state it encodes."""
    from tessera.alphabet import grid_for_name
    from tessera.kernel_window_gemv import WindowGemvUnit, default_plan
    from window_pack_reference import pack_bitstream

    gen = torch.Generator().manual_seed(seed)
    rates = tuple(int(r) for r in rates)
    cols = len(rates)
    codes = torch.stack([torch.randint(0, 1 << r, (rows,), generator=gen, dtype=torch.int32) for r in rates], 1)
    rep = pack_bitstream(codes, rates)
    rep = replace(rep, words=rep.words.to(device).contiguous(), perm=rep.perm.to(device).contiguous(),
                  runs=rep.runs.to(device).contiguous())
    size = 1 << window_bits
    init = (torch.randint(0, size, (cols,), generator=gen, dtype=torch.int32) if start
            else torch.zeros(cols, dtype=torch.int32))
    scale = (0.25 + torch.rand(rows, generator=gen)).to(device).contiguous()
    if family == "value":
        table = (torch.randn(size, generator=gen) * 0.25).to(torch.bfloat16).to(device).contiguous()
        codes_of_state = native = None
    else:
        grid = grid_for_name("E4M3")
        state_codes = torch.randint(0, len(grid.native), (size,), generator=gen, dtype=torch.int64)
        native = torch.tensor(grid.native, dtype=torch.uint8, device=device)
        table = native.view(torch.float8_e4m3fn).float()[state_codes.to(device)].to(torch.bfloat16).contiguous()
        codes_of_state = state_codes.to(device=device, dtype=torch.uint8).contiguous()
    unit = WindowGemvUnit(
        rep=rep, table=table, scale=scale, window_bits=window_bits,
        plan=default_plan(rep.rows, rep.cols, 1, table_dtype=torch.bfloat16, window_bits=window_bits),
        codes_of_state=codes_of_state, native=native, family=family,
        initial_state=init.to(device), row_offset=int(start))
    return unit, codes.long(), init.long()


def states(codes, rates, init, window_bits):
    """The window state of every [row, column], from the recurrence alone."""
    mask = (1 << window_bits) - 1
    shift = torch.tensor(rates, dtype=torch.int64)
    state, out = init.clone(), torch.empty_like(codes)
    for n in range(codes.shape[0]):
        state = ((state << shift) | codes[n]) & mask
        out[n] = state
    return out


def expected_values(unit, codes, init):
    """Decoded unscaled weights in original order: BF16 bits, or E4M3FN bytes."""
    s = states(codes, unit.rep.rates, init, unit.window_bits)
    if unit.family == "value":
        return unit.table.cpu().view(torch.int16)[s]
    return unit.native.cpu()[unit.codes_of_state.cpu().long()][s]


def decoded(stack, family):
    """CPU reference decode of a packed stack, [E, P, N, K] in original order."""
    from tessera import rdna_regdirect_bf16
    from tessera.rdna_fragment_wire import decode_rdna_fragment

    if family == "value":
        return rdna_regdirect_bf16.dump(stack).view(torch.int16)
    return decode_rdna_fragment(stack.wire, stack.tables)


def repack_unit(unit, family):
    from tessera import rdna_regdirect, rdna_regdirect_bf16

    return (rdna_regdirect_bf16.repack_bf16_unit if family == "value" else rdna_regdirect.repack_e4m3_unit)(
        unit, device="cpu")


def prepared_bytes(stack, family):
    from tessera import rdna_regdirect, rdna_regdirect_bf16

    return (rdna_regdirect_bf16 if family == "value" else rdna_regdirect).prepared_bytes(stack)


@pytest.fixture
def cpu_rdna(monkeypatch):
    """Serve the RDNA owners on CPU tensors: the device gate is the only stub."""
    from tessera.serving import rdna_target

    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *a, **k: "gfx1201")
    return lambda *a, **k: None


# ---------------------------------------------------------------------------
# Pillar 1a: BF16 dense reads rates 9..14
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window_bits", (12, 14))
@pytest.mark.parametrize("q256", WIDE + WIDE_FRACTIONAL)
def test_bf16_dense_decodes_every_rate_above_8_exactly(q256, window_bits):
    rates = schedule(q256, 64)
    unit, codes, init = channel_unit(96, rates, family="value", window_bits=window_bits, start=True, seed=q256)
    stack = repack_unit(unit, "value")
    assert torch.equal(decoded(stack, "value")[0, 0], expected_values(unit, codes, init))
    # The highest slot rate is read off rate_offsets; nothing restates it.
    assert int(stack.wire.rate_offsets.diff(dim=1).max()) == max(rates)


@pytest.mark.parametrize("q256", WIDE + WIDE_FRACTIONAL)
def test_bf16_dense_module_above_rate_8_prices_what_it_serves(cpu_rdna, q256):
    from tessera.resident_pricing import rdna_dense_resident_bytes
    from tessera.serving import rdna_window_dispatch as rd_win
    from tessera.serving_parts import dense_resident_bytes_resident_mode

    rates = schedule(q256, 128)
    unit, _, _ = channel_unit(80, rates, family="value", seed=q256)
    mod = rd_win.prepare_rdna_window_dense([("q", unit)], family="value", device="cpu", warm=cpu_rdna)
    roles = [{"rows": 80, "cols": 128, "rates": rates, "window_bits": 14, "tile_rows": 64}]
    served = mod.packed_bytes() + mod.row_scale().nbytes
    for backend in ("gfx1151", "gfx1201"):
        assert rdna_dense_resident_bytes("TESSERA_BF16", 80, 128, roles, backend=backend) == served
        assert dense_resident_bytes_resident_mode(
            "TESSERA_BF16", 80, 128, native_roles=roles, backend=backend,
            activation_contract=BF16_ACTIVATION_CONTRACT) == served


def test_rates_above_8_stay_bf16_dense_only(cpu_rdna):
    from tessera.rdna_regdirect_launch import rdna_window_layout_reason
    from tessera.resident_pricing import rdna_routed_stack_resident_bytes
    from tessera.serving import rdna_target
    from tessera.serving import rdna_window_dispatch as rd_win

    rates = (9,) * 64
    bf16, _, _ = channel_unit(64, rates, family="value")
    e4m3, _, _ = channel_unit(64, rates, family="e4m3")
    assert rdna_target.rdna_unit_refusal(bf16, family="value") is None
    assert "1..8" in rdna_target.rdna_unit_refusal(bf16, family="value", routed=True)
    assert "1..8" in rdna_target.rdna_unit_refusal(e4m3, family="e4m3")
    assert "1..14" in rdna_window_layout_reason(64, 64, 14, (15,) * 64, paired=False, rate_max=14)
    with pytest.raises(ValueError, match="1..8"):
        rd_win.prepare_rdna_window_dense([("q", e4m3)], family="e4m3", device="cpu", warm=cpu_rdna)
    with pytest.raises(ValueError, match="1..8"):
        rd_win.prepare_rdna_window_moe_from_units([bf16], [bf16], [bf16], family="value", device="cpu",
                                                  warm=cpu_rdna)
    layouts = [{"expert": 0, "group": "w2", "projection": "down_proj", "rows": 64, "cols": 64,
                "rates": rates, "window_bits": 14}]
    with pytest.raises(ValueError, match="1..8"):
        rdna_routed_stack_resident_bytes("TESSERA_BF16", 1, layouts, backend="gfx1201")


# ---------------------------------------------------------------------------
# Pillar 1b: fractional rungs sort columns, not groups
# ---------------------------------------------------------------------------

def _fractional_cases():
    for family in FAMILIES:
        for q256 in FRACTIONAL + (WIDE_FRACTIONAL if family == "value" else ()):
            yield family, q256


@pytest.mark.parametrize("family,q256", list(_fractional_cases()))
def test_fractional_rungs_decode_exactly_and_price_exactly(family, q256):
    from tessera.resident_pricing import rdna_regdirect_stack_bytes

    rates = schedule(q256, 128)
    assert len(set(rates)) == 2 and any(len(set(rates[g:g + 16])) > 1 for g in range(0, 128, 16))
    unit, codes, init = channel_unit(80, rates, family=family, start=True, seed=q256)
    stack = repack_unit(unit, family)
    assert torch.equal(decoded(stack, family)[0, 0], expected_values(unit, codes, init))
    # A slot is 16 sorted columns: the permutation is per column.
    assert stack.wire.kperm.shape == (1, 128)
    for backend in ("gfx1151", "gfx1201"):
        assert prepared_bytes(stack, family) == rdna_regdirect_stack_bytes(
            FAMILIES[family], 80, rates, projection_group="down", window_bits=14, experts=1,
            backend=backend, rate_max=14 if family == "value" else 8)


@pytest.mark.parametrize("family", FAMILIES)
def test_integer_rungs_keep_the_group_permutation(family):
    rates = (3,) * 32 + (5,) * 16 + (4,) * 16
    unit, codes, init = channel_unit(64, rates, family=family, start=True, seed=7)
    stack = repack_unit(unit, family)
    assert stack.wire.kperm.shape == (1, 4)
    assert stack.wire.kperm.tolist() == [[0, 1, 3, 2]]
    assert torch.equal(decoded(stack, family)[0, 0], expected_values(unit, codes, init))


def test_a_rate_count_off_16_columns_is_refused_by_name():
    from tessera.rdna_fragment_wire import repack_codes
    from tessera.rdna_regdirect_launch import rdna_window_layout_reason
    from tessera.resident_pricing import rdna_regdirect_stack_bytes

    rates = schedule(896, 48)  # 24 columns at rate 3 and 24 at rate 4
    assert sorted(set(rates)) == [3, 4]
    reason = rdna_window_layout_reason(64, 48, 14, rates, paired=False)
    assert "multiple of 16" in reason
    with pytest.raises(GrammarError, match="multiple of 16"):
        repack_codes(torch.zeros((1, 64, 48), dtype=torch.uint8), rates, projection_group="down", window_bits=14)
    with pytest.raises(ValueError, match="multiple of 16"):
        rdna_regdirect_stack_bytes("TESSERA_FP8", 64, rates, projection_group="down", window_bits=14)


def test_e2m1_keeps_group_aligned_rates_because_its_scales_are():
    from tessera.rdna_regdirect_launch import rdna_window_layout_reason
    from tessera.resident_pricing import rdna_regdirect_stack_bytes

    rates = schedule(896, 64)
    assert "inside an original K=16 group" in rdna_window_layout_reason(64, 64, 14, rates, paired=True)
    assert rdna_window_layout_reason(64, 64, 14, rates, paired=False) is None
    with pytest.raises(ValueError, match="inside an original K=16 group"):
        rdna_regdirect_stack_bytes("TESSERA_NVFP4", 64, rates, projection_group="down", window_bits=14)


# ---------------------------------------------------------------------------
# Pillar 2: per-role mixed rungs in one fused dense module (sidecar_q256 list form)
# ---------------------------------------------------------------------------

MIXED_MODULES = {
    # name: (family, [(role, rows, q256)])
    "qkv_proj": ("e4m3", [("q_proj", 128, 1536), ("k_proj", 64, 1280), ("v_proj", 64, 1024)]),
    "qkv_proj_fractional": ("e4m3", [("q_proj", 128, 1408), ("k_proj", 64, 896), ("v_proj", 64, 640)]),
    "qkv_proj_bf16_wide": ("value", [("q_proj", 128, 2560), ("k_proj", 64, 1536), ("v_proj", 64, 896)]),
    "gate_up_proj": ("value", [("gate_proj", 96, 1536), ("up_proj", 96, 1024)]),
    "in_proj_qkvz": ("e4m3", [("in_proj_qkv", 192, 1024), ("in_proj_z", 64, 1536)]),
    "in_proj_ba": ("value", [("in_proj_b", 16, 1024), ("in_proj_a", 16, 1152)]),
}


def _mixed_module(name, two_term, warm, *, cols=128, cut=None, seed=0):
    from tessera.serving import rdna_window_dispatch as rd_win

    family, members = MIXED_MODULES[name]
    units, roles = [], []
    for i, (role, rows, q256) in enumerate(members):
        rates = schedule(q256, cols if cut is None else 2 * cols)
        if cut is not None:
            rates = rates[cut * cols:(cut + 1) * cols]
        unit, codes, init = channel_unit(rows, rates, family=family, start=cut is None and i == 0, seed=seed + i)
        units.append((role, unit, codes, init))
        roles.append({"rows": rows, "cols": cols, "rates": rates, "window_bits": 14, "tile_rows": 64})
    mod = rd_win.prepare_rdna_window_dense([(r, u) for r, u, _, _ in units], family=family, device="cpu",
                                           two_term=two_term, warm=warm)
    return family, units, roles, mod


@pytest.mark.parametrize("two_term", (False, True))
@pytest.mark.parametrize("cut", (None, 0, 1))
@pytest.mark.parametrize("name", sorted(MIXED_MODULES))
def test_mixed_rung_dense_modules_serve_and_price_each_role(cpu_rdna, name, cut, two_term):
    from tessera.resident_pricing import rdna_dense_resident_bytes
    from tessera.serving_parts import dense_resident_bytes_resident_mode

    if two_term and MIXED_MODULES[name][0] != "e4m3":
        pytest.skip("two-term activations are an E4M3 contract")
    family, units, roles, mod = _mixed_module(name, two_term, cpu_rdna, cut=cut, seed=len(name))
    assert mod.role_names == tuple(r for r, _, _, _ in units)
    for (_, unit, codes, init), stack in zip(units, mod._PreparedRdnaWindowDenseModule__stacks):
        assert torch.equal(decoded(stack, family)[0, 0], expected_values(unit, codes, init))
    rows = sum(role["rows"] for role in roles)
    served = mod.packed_bytes() + mod.row_scale().nbytes
    contract = CONTRACT[(family, two_term)]
    for backend in ("gfx1151", "gfx1201"):
        assert rdna_dense_resident_bytes(FAMILIES[family], rows, 128, roles, backend=backend,
                                         activation_contract=contract) == served
        assert dense_resident_bytes_resident_mode(FAMILIES[family], rows, 128, native_roles=roles,
                                                  backend=backend, activation_contract=contract) == served


def test_native_window_serves_fractional_and_wide_roles_on_rdna(monkeypatch, cpu_rdna):
    from types import SimpleNamespace

    from tessera.rdna_regdirect_launch import LANE_RDNA_REGDIRECT
    from tessera.serving import native_window as nw
    from tessera.serving import rdna_target
    from tessera.serving.scheme import TESSERA_BF16, TESSERA_FP8
    from tessera.serving.sharding import plan_shard

    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: True)
    monkeypatch.setattr(nw, "_warm_rdna_window_extensions", cpu_rdna)
    monkeypatch.setattr(nw, "_require_route_unit", lambda *a, **k: None)
    for family, window_family, two_term, rungs in (
        (TESSERA_BF16, "value", False, (2560, 896)),
        (TESSERA_FP8, "e4m3", False, (1408, 1024)),
        (TESSERA_FP8, "e4m3", True, (896, 1920)),
    ):
        units = {name: channel_unit(64, schedule(q, 64), family=window_family, seed=q)[0]
                 for name, q in zip(("q", "k"), rungs)}
        monkeypatch.setattr(nw, "prepare_window_compact", lambda wire, **kw: units[wire.name])
        plan = plan_shard("layer", roles=[("q", 64), ("k", 64)], columns=64, out_partitions=[64, 64],
                          in_size=64, tp_rank=0, tp_size=1, input_size=64, output_size=128)
        compact = [(n, SimpleNamespace(name=n, metadata=SimpleNamespace())) for n in ("q", "k")]
        prepared = nw.prepare_dense_native_module(compact, plan, family=family, device="cpu", two_term=two_term)
        assert prepared.lane == LANE_RDNA_REGDIRECT, prepared.lane_reason


# ---------------------------------------------------------------------------
# Pillar 3: routed w13 != w2 and expert strata
# ---------------------------------------------------------------------------

#: (w13 q256, w2 q256) of each storage expert, sorted into strata as expert_classes stores them.
STRATA = {
    "integer": [(768, 1024), (768, 1024), (1024, 1280), (1536, 1536)],
    "fractional": [(768, 1024), (896, 1152), (896, 1152), (1536, 1920)],
}


def _strata_units(family, strata, hidden=128, inter=64):
    gate, up, down, truth = [], [], [], []
    for e, (q13, q2) in enumerate(STRATA[strata]):
        r13, r2 = schedule(q13, hidden), schedule(q2, inter)
        g = channel_unit(inter, r13, family=family, start=e == 1, seed=10 * e)
        u = channel_unit(inter, r13, family=family, seed=10 * e + 1)
        d = channel_unit(hidden, r2, family=family, start=e == 2, seed=10 * e + 2)
        gate.append(g[0]), up.append(u[0]), down.append(d[0])
        truth.append((g, u, d))
    return gate, up, down, truth


@pytest.mark.parametrize("strata", sorted(STRATA))
@pytest.mark.parametrize("family,two_term", [("value", False), ("e4m3", False), ("e4m3", True)])
def test_routed_strata_decode_and_price_each_expert(cpu_rdna, family, two_term, strata):
    from tessera.resident_pricing import rdna_routed_stack_resident_bytes
    from tessera.serving import rdna_window_dispatch as rd_win

    gate, up, down, truth = _strata_units(family, strata)
    owner = rd_win.prepare_rdna_window_moe_from_units(gate, up, down, family=family, device="cpu",
                                                      two_term=two_term, warm=cpu_rdna)
    w13, w2 = decoded(owner.w13, family), decoded(owner.w2, family)
    for e, (g, u, d) in enumerate(truth):
        assert torch.equal(w13[e, 0], expected_values(*g)), e
        assert torch.equal(w13[e, 1], expected_values(*u)), e
        assert torch.equal(w2[e, 0], expected_values(*d)), e
    layouts = [{"expert": e, "group": group, "projection": proj, "rows": unit.rows, "cols": unit.cols,
                "rates": unit.rep.rates, "window_bits": 14}
               for e in range(len(gate))
               for group, proj, unit in (("w13", "gate_proj", gate[e]), ("w13", "up_proj", up[e]),
                                         ("w2", "down_proj", down[e]))]
    for backend in ("gfx1151", "gfx1201"):
        units_bytes, stack_bytes = rdna_routed_stack_resident_bytes(
            FAMILIES[family], len(gate), layouts, backend=backend, activation_contract=CONTRACT[(family, two_term)])
        assert units_bytes == owner.resident_bytes()
        assert stack_bytes == 4 * len(gate)


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_multi_class_bundles_unpack_and_serve_each_stratum(cpu_rdna, family):
    """Flat words and runs of a mixed stack (word_runs) recover each expert's own schedule on RDNA."""
    from tessera.native_window_moe import PackedWindowMoeBundles, WindowUnitAxis
    from tessera.serving import rdna_target
    from tessera.serving import rdna_window_dispatch as rd_win
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    gate, up, down, truth = _strata_units(family, "fractional")
    experts = len(gate)
    sizes = lambda units: [(u.rep.n_tiles * u.rep.tile_words, len(set(u.rep.rates))) for u in units]
    w13 = WindowUnitAxis(experts, ("gate_proj", "up_proj"), family=family,
                         word_runs={"gate_proj": sizes(gate), "up_proj": sizes(up)})
    w2 = WindowUnitAxis(experts, ("down_proj",), family=family, word_runs={"down_proj": sizes(down)})
    for e in range(experts):
        w13.put("gate_proj", e, gate[e])
        w13.put("up_proj", e, up[e])
        w2.put("down_proj", e, down[e])
    soa13, soa2 = w13.finish(), w2.finish()

    def wrap(slot):
        return prepare_grouped_window_gemm_from_soa(
            words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"], native_all=slot["native"],
            scale_all=slot["scale"], runs_all=slot["runs"], init_all=slot["init"], has_init=slot["has_init"],
            word_off=slot["word_off"], tile_words=slot["tile_words"], total_words=slot["total_words"],
            run_off=slot["run_off"], perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"],
            experts=experts, window_bits=slot["window_bits"], family=family,
            word_layout=str(slot.get("word_layout", "legacy")))

    classes = [{"start": 0, "end": 1, "q256": {"w13": [768, 768], "w2": [1024]}},
               {"start": 1, "end": 3, "q256": {"w13": [896, 896], "w2": [1152]}},
               {"start": 3, "end": 4, "q256": {"w13": [1536, 1536], "w2": [1920]}}]
    bundles = PackedWindowMoeBundles(gate=wrap(soa13["gate_proj"]), up=wrap(soa13["up_proj"]),
                                     down=wrap(soa2["down_proj"]), family=family, expert_classes=classes)
    assert bundles.down.words_all.ndim == 1 and bundles.down.runs_all.ndim == 2
    for units, bundle in ((gate, bundles.gate), (down, bundles.down)):
        recovered = rdna_target.units_from_grouped_bundle(bundle, "strata")
        assert [u.rep.rates for u in recovered] == [u.rep.rates for u in units]
    owner = rd_win.prepare_rdna_window_moe_from_packed(bundles, warm=cpu_rdna)
    w13d, w2d = decoded(owner.w13, family), decoded(owner.w2, family)
    for e, (g, u, d) in enumerate(truth):
        assert torch.equal(w13d[e, 0], expected_values(*g)), e
        assert torch.equal(w13d[e, 1], expected_values(*u)), e
        assert torch.equal(w2d[e, 0], expected_values(*d)), e


def test_moe_route_t2_stack_admits_fractional_strata_and_refuses_split_slots():
    from tessera.serving import moe_route

    classes = [{"start": 0, "end": 2, "q256": {"w13": [896, 896], "w2": [1152]}},
               {"start": 2, "end": 4, "q256": {"w13": [1536, 1536], "w2": [1920]}}]
    moe_route._require_rdna_routed_t2_stack(128, 64, classes, 1)
    with pytest.raises(GrammarError, match="multiple of 16"):
        moe_route._require_rdna_routed_t2_stack(48, 64, classes, 1)


def test_nvfp4_intake_resolves_each_storage_experts_own_rungs(monkeypatch):
    from tessera.serving import nvfp4_moe_route

    facts = dict(family="TESSERA_NVFP4", grid="E2M1x2", body="WINDOW", plane="lut16", wire_stride=8)
    groups = {
        "w13": {**facts, "columns": 128, "roles": [["gate_proj", 64], ["up_proj", 64]],
                "role_q256": [1024, 1024], "expert_role_q256": [[640, 640], [896, 896]]},
        "w2": {**facts, "columns": 64, "roles": [["down_proj", 128]], "role_q256": [1024],
               "expert_role_q256": [[1024], [768]]},
    }
    monkeypatch.setattr(nvfp4_moe_route, "_packed_group_shard_plan", lambda *a: None)
    intake = nvfp4_moe_route._ExpertIntake({"groups": groups}, "m.experts", 0, 1)
    seen = []

    def parse(blob, role, target, **kw):
        seen.append(role["q256"])
        raise GrammarError("stop")

    monkeypatch.setattr("tessera.serving.scheme.parse_compact_tessera_expert_blob", parse)
    for expert in (0, 1):
        for group, index in (("w13", 0), ("w13", 1), ("w2", 0)):
            with pytest.raises(GrammarError, match="stop"):
                intake.take(group, index, expert, b"", "cpu")
    assert seen == [640, 640, 1024, 896, 896, 768]


def lut_unit(rows, rates, *, seed):
    """A compact E2M1x2 LUT unit (rows are weight rows; codes cover row pairs) and its codes."""
    from tessera.compact_prep import WindowLutUnit
    from tessera.lane_planes import pack_scale_nibbles
    from window_pack_reference import pack_bitstream

    gen = torch.Generator().manual_seed(seed)
    cols = len(rates)
    codes = torch.stack([torch.randint(0, 1 << r, (rows // 2,), generator=gen, dtype=torch.int32)
                         for r in rates], 1)
    scale_plane = pack_scale_nibbles(torch.randint(0, 16, (rows, cols // 16), generator=gen), rows, cols)
    unit = WindowLutUnit(
        rep=pack_bitstream(codes, tuple(rates)), codes=torch.randint(0, 256, (1 << 14,), generator=gen,
                                                                       dtype=torch.uint8),
        scale_plane=scale_plane.contiguous(), scale_lut=torch.randint(0x20, 0x48, (16,), generator=gen,
                                                                      dtype=torch.uint8),
        global_scale=0.5, window_bits=14, rows=rows, cols=cols, arity=2, half=16,
        initial_state=torch.zeros(cols, dtype=torch.int32), row_offset=0)
    return unit, codes


def test_nvfp4_strata_load_through_flat_bundles_to_the_rdna_owner(cpu_rdna):
    """Two E2M1 strata: the intake's declared sizes fit the real units, and the RDNA owner holds the price."""
    from types import SimpleNamespace

    from tessera.kernel_window_gemv import unpack_tile_words
    from tessera.native_window_moe import PackedWindowMoeBundles, WindowUnitAxis
    from tessera.resident_pricing import rdna_routed_stack_resident_bytes
    from tessera.serving import rdna_a4_dispatch, rdna_target
    from tessera.serving.moe_route import _mixed_axis_word_runs
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    hidden, inter, experts = 128, 64, 3
    # Storage order: stratum 0 (expert 0) at 640/1024, stratum 1 (experts 1, 2) at 896/768.
    q13, q2 = [[640, 640], [896, 896], [896, 896]], [[1024], [768], [768]]
    facts = dict(grid="E2M1x2", body="WINDOW", plane="lut16", family="TESSERA_NVFP4", wire_stride=8)
    declared = {"groups": {
        "w13": {**facts, "columns": hidden, "roles": [["gate_proj", inter], ["up_proj", inter]],
                "expert_role_q256": q13},
        "w2": {**facts, "columns": inter, "roles": [["down_proj", hidden]], "expert_role_q256": q2}}}
    sizes = _mixed_axis_word_runs(declared, {"w13": SimpleNamespace(axis=None), "w2": SimpleNamespace(axis=None)})
    units, truth = {"gate_proj": [], "up_proj": [], "down_proj": []}, {}
    for e in range(experts):
        for part, rows, cols, q in (("gate_proj", inter, hidden, q13[e][0]), ("up_proj", inter, hidden, q13[e][1]),
                                    ("down_proj", hidden, inter, q2[e][0])):
            unit, codes = lut_unit(rows, schedule(2 * q, cols), seed=100 * e + len(part))
            units[part].append(unit)
            truth[part, e] = codes
    axes = {"w13": WindowUnitAxis(experts, ("gate_proj", "up_proj"), family="e2m1", word_runs=sizes["w13"]),
            "w2": WindowUnitAxis(experts, ("down_proj",), family="e2m1", word_runs=sizes["w2"])}
    for part, group in (("gate_proj", "w13"), ("up_proj", "w13"), ("down_proj", "w2")):
        for e, unit in enumerate(units[part]):
            axes[group].put(part, e, unit)
    soa = {group: axis.finish() for group, axis in axes.items()}

    def wrap(slot):
        return prepare_grouped_window_gemm_from_soa(
            words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"], native_all=slot["native"],
            scale_all=slot["scale"], runs_all=slot["runs"], init_all=slot["init"], has_init=slot["has_init"],
            word_off=slot["word_off"], tile_words=slot["tile_words"], total_words=slot["total_words"],
            run_off=slot["run_off"], perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"],
            experts=experts, window_bits=slot["window_bits"], family="e2m1",
            scale_plane_all=slot["scale_plane"], scale_lut_all=slot["scale_lut"], global_all=slot["global_scale"],
            word_layout=str(slot.get("word_layout", "legacy")))

    classes = [{"start": 0, "end": 1, "q256": {"w13": [640, 640], "w2": [1024]}},
               {"start": 1, "end": 3, "q256": {"w13": [896, 896], "w2": [768]}}]
    bundles = PackedWindowMoeBundles(gate=wrap(soa["w13"]["gate_proj"]), up=wrap(soa["w13"]["up_proj"]),
                                     down=wrap(soa["w2"]["down_proj"]), family="e2m1", expert_classes=classes)
    for part, bundle in (("gate_proj", bundles.gate), ("down_proj", bundles.down)):
        for e, unit in enumerate(rdna_target.units_from_grouped_bundle(bundle, "strata")):
            assert unit.rep.rates == units[part][e].rep.rates, (part, e)
            assert torch.equal(unpack_tile_words(unit.rep).long(), truth[part, e].long()), (part, e)
    # The CUDA E2M1 lane reads one run table per stack, so it refuses these strata by name.
    from tessera.routed_fused import _run_stack_reason
    for name, bundle in (("gate", bundles.gate), ("up", bundles.up), ("down", bundles.down)):
        assert isinstance(_run_stack_reason(name, bundle, experts), str), name
    owner = rdna_a4_dispatch.prepare_rdna_a4_moe_from_packed(bundles, gs13=1.25, gs2=0.75, warm=cpu_rdna)
    layouts = [{"expert": e, "group": group, "projection": part, "rows": unit.rows, "cols": unit.cols,
                "rates": unit.rep.rates, "window_bits": 14}
               for part, group in (("gate_proj", "w13"), ("up_proj", "w13"), ("down_proj", "w2"))
               for e, unit in enumerate(units[part])]
    units_bytes, stack_bytes = rdna_routed_stack_resident_bytes("TESSERA_NVFP4", experts, layouts, backend="gfx1201")
    assert units_bytes == owner.resident_bytes()
    assert stack_bytes == 4 * experts


def test_nvfp4_strata_plan_for_rdna_validate_and_finalize(monkeypatch, cpu_rdna):
    """An RDNA export plans E2M1 strata, its sidecar validates, and the RDNA owner finalizes them.

    CUDA's fused E2M1 lane reads one run table per stack: its plan refuses the strata by name.
    """
    import sys
    import types

    from tessera import compact_prep, export_serving as export, rdna_quant, rdna_regdirect_a4
    from tessera.fused import pack_fused
    from tessera.serving import backend, nvfp4_moe_route, rdna_target
    from tessera.serving.rdna_a4_dispatch import ResidentRdnaA4MoE
    from tessera.serving.scheme import TESSERA_NVFP4, validate_tessera_moe_scheme
    from serving_nvfp4_moe_route_support import _layer, _load_wires
    from window_lut_reference import prepare_reference, window_blob
    from window_nvfp4_serving_support import install_moe_protocol

    stack, hidden, inter, experts = "model.layers.0.mlp.experts", 512, 512, 2
    roles = ("gate_proj", "up_proj", "down_proj")
    shapes = {f"{stack}.{e}.{role}.weight": (hidden, inter) if role == "down_proj" else (inter, hidden)
              for e in range(experts) for role in roles}
    config = {"hidden_size": hidden, "moe_intermediate_size": inter, "num_experts": experts}
    # Expert 1 is a lower stratum, so it is stored first: expert_ids [1, 0].
    choice = {"grid": "E2M1x2", "q256": 896, "unit_q256": {f"{stack}.1.{role}": 768 for role in roles}}
    with pytest.raises(SystemExit, match="one schedule per stack"):
        export.project_expert_plan(shapes, config, {stack: choice}, target_platform="sm_121")
    record = export.project_expert_plan(shapes, config, {stack: choice}, target_platform="gfx1201")["stacks"][stack]
    assert record["expert_ids"] == [1, 0]
    rung = {e: 768 if e == 1 else 896 for e in range(experts)}

    wires = {}
    for storage, logical in enumerate(record["expert_ids"]):
        for index, (shard, part) in enumerate(zip(("w1", "w3", "w2"), roles)):
            blob = window_blob(rung[logical], seed=7 * logical + index, name=part)
            wires[storage, shard] = pack_fused([(part, hidden if part == "down_proj" else inter, blob)])
    groups = {
        "w13": {"rows": 2 * inter, "columns": hidden, "q256": export.expert_group_q256(record, "w13"),
                "wire_stride": max(len(wires[e, s]) for e in range(experts) for s in ("w1", "w3")),
                "roles": [["gate_proj", inter], ["up_proj", inter]]},
        "w2": {"rows": hidden, "columns": inter, "q256": export.expert_group_q256(record, "w2"),
               "wire_stride": max(len(wires[e, "w2"]) for e in range(experts)), "roles": [["down_proj", hidden]]}}
    scheme = {"family": TESSERA_NVFP4, "structure": "routed_moe", "grid": "E2M1x2", "body": "WINDOW",
              "plane": "LUT", "experts": experts, "expert_ids": record["expert_ids"],
              "expert_classes": record["expert_classes"], "groups": groups}
    declared = validate_tessera_moe_scheme(scheme, stack)
    assert declared["groups"]["w13"]["expert_role_q256"] == [[768, 768], [896, 896]]

    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    install_moe_protocol(monkeypatch)
    monkeypatch.setattr(backend, "require_platform_backs", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(compact_prep, "prepare_window_lut_compact", prepare_reference)
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: True)
    for module in (rdna_quant, rdna_regdirect_a4):
        monkeypatch.setattr(module, "_extension", lambda *a, **k: None)
    layer = _layer()
    method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(scheme, stack, "resident", layer)
    method.create_weights(layer, experts, hidden, inter, torch.bfloat16)
    _load_wires(method, layer, wires)
    layer.w13_input_global_scale.data.fill_(1)
    layer.w2_input_global_scale.data.fill_(1)
    method.process_weights_after_loading(layer)
    owner = layer.tessera_routed_fused
    assert isinstance(owner, ResidentRdnaA4MoE) and owner.experts == experts
    assert layer.tessera_expert_inverse.tolist() == [1, 0]
    # Each storage expert keeps its own code rate: 2 * q256 / 256 per E2M1 pair.
    for stacked in (owner.w13, owner.w2):
        slot = stacked.rate_offsets.diff(dim=1)
        assert slot[0].unique().tolist() == [6] and slot[1].unique().tolist() == [7]


def test_rate_bounds_follow_family_and_launch():
    """14 is the BF16 dense one-projection bound; every routed, gate/up and non-BF16 launch reads 1..8."""
    from tessera import rdna_regdirect_bf16
    from tessera.resident_pricing import rdna_regdirect_stack_bytes

    rates = (9,) * 64
    assert rdna_regdirect_stack_bytes("TESSERA_BF16", 64, rates, projection_group="down", window_bits=14,
                                      rate_max=14) > 0
    for family, group, experts in (("TESSERA_FP8", "down", 1), ("TESSERA_NVFP4", "down", 1),
                                   ("TESSERA_BF16", "gate_up", 1), ("TESSERA_BF16", "down", 2)):
        with pytest.raises(ValueError, match="rate_max 14"):
            rdna_regdirect_stack_bytes(family, 64, rates, projection_group=group, window_bits=14,
                                       experts=experts, rate_max=14)
    unit, _, _ = channel_unit(64, rates, family="value")
    with pytest.raises(GrammarError, match="rate_max 14"):
        rdna_regdirect_bf16.repack_bf16_stack([(unit, unit)], rate_max=14)


def test_a_wide_stack_is_refused_by_the_routed_launch_whatever_it_claims():
    """The highest slot rate is read from rate_offsets, not restated: a rate-9 stack never reaches a routed launch."""
    from tessera import rdna_regdirect_bf16
    from tessera.rdna_fragment_wire import RDNAFragmentWire
    from tessera.routed_class_dispatch import _rdna_route_planes, _rdna_routing

    unit, _, _ = channel_unit(64, (9,) * 64, family="value")
    stack = rdna_regdirect_bf16.repack_bf16_unit(unit)
    # The stack as the custom op rebuilds it from its planes: nothing restates the rate.
    rebuilt = rdna_regdirect_bf16.BF16Stack(RDNAFragmentWire(*stack.wire.planes(), 64, 14), stack.tables,
                                            stack.scales)
    ids, weights = torch.zeros((2, 1), dtype=torch.int32), torch.ones((2, 1))
    routing = rdna_regdirect_bf16.route(ids, weights, 1)
    with pytest.raises(GrammarError, match="1..8"):
        rdna_regdirect_bf16.routed_down(torch.zeros((2, 64), dtype=torch.bfloat16), rebuilt, routing)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("q256", (1024, 896))
@pytest.mark.parametrize("fault", ("duplicate", "out_of_range"))
def test_a_bad_kperm_is_refused_before_any_launch(family, q256, fault):
    """kperm drives the DUMP scatter and the activation gathers: a duplicate or out-of-range entry is refused."""
    from tessera import rdna_regdirect, rdna_regdirect_bf16
    from tessera.rdna_fragment_wire import RDNAFragmentWire

    unit, _, _ = channel_unit(64, schedule(q256, 64), family=family)
    stack = repack_unit(unit, family)
    kperm = stack.wire.kperm.clone()
    if fault == "duplicate":
        kperm[0, 0] = kperm[0, 1]
    else:
        kperm[0, -1] = kperm.shape[1]
    w = stack.wire
    bad = RDNAFragmentWire(w.words, w.seeds, kperm, w.rate_offsets, w.expert_offsets, w.rows, w.window_bits)
    if family == "value":
        with pytest.raises(GrammarError, match="kperm"):
            rdna_regdirect_bf16.dump(rdna_regdirect_bf16.BF16Stack(bad, stack.tables, stack.scales))
    else:
        with pytest.raises(GrammarError, match="kperm"):
            rdna_regdirect.dump(bad, stack.tables)


def test_tied_vocabulary_prices_only_what_the_gather_reads():
    """The RDNA gather writes whole K=16 groups: a fractional tied schedule is refused, not priced."""
    from tessera.resident_pricing import rdna_dense_resident_bytes

    for family in ("TESSERA_BF16", "TESSERA_FP8"):
        rates = schedule(896, 64)
        roles = [{"rows": 64, "cols": 64, "rates": rates, "window_bits": 14, "tile_rows": 64}]
        assert rdna_dense_resident_bytes(family, 64, 64, roles, backend="gfx1201") > 0
        with pytest.raises(ValueError, match="K=16 group"):
            rdna_dense_resident_bytes(family, 64, 64, roles, backend="gfx1201", tied_vocab=True)
    wide = [{"rows": 64, "cols": 64, "rates": schedule(2304, 64), "window_bits": 14, "tile_rows": 64}]
    assert rdna_dense_resident_bytes("TESSERA_BF16", 64, 64, wide, backend="gfx1201", tied_vocab=True) > 0


# ---------------------------------------------------------------------------
# Host-compiled helpers: wide bit extraction and Qwen4 E=256, top_k=8 routing
# ---------------------------------------------------------------------------

def _host_compiler():
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("requires a host C++17 compiler")
    return compiler


def _run_host(tmp_path, source, *args, stdin=None):
    binary = tmp_path / Path(source).stem
    subprocess.run([_host_compiler(), "-std=c++17", "-O1", "-I", str(ROOT / "src/tessera/serving/csrc"),
                    str(ROOT / source), "-o", str(binary)], check=True)
    return subprocess.run([str(binary), *map(str, args)], input=stdin, stdout=subprocess.PIPE, text=True,
                          check=True).stdout


@pytest.mark.parametrize("rate", range(9, 15))
def test_host_wide_rate_extraction_reads_packed_words(tmp_path, rate):
    """The kernel's own R=9..14 bit reader, compiled for the host, recovers every packed code."""
    from tessera.rdna_fragment_wire import repack_codes

    gen = torch.Generator().manual_seed(rate)
    rows, cols = 64, 16
    codes = torch.randint(0, 1 << rate, (1, rows, cols), generator=gen, dtype=torch.int32)
    wire = repack_codes(codes, (rate,) * cols, projection_group="down", window_bits=14, rate_max=14)
    words = wire.words.view(torch.int32).tolist()
    out = _run_host(tmp_path, "tests/csrc/rdna_wide_rate_bits.cpp", rate,
                    stdin=" ".join(str(w & 0xFFFFFFFF) for w in words))
    got = torch.tensor([int(v) for v in out.split()], dtype=torch.int64).reshape(32, 4, 8)
    # Lane h * 16 + u holds row 16 * wave + u and columns 8 * h + j.
    want = codes[0].long().reshape(4, 16, 2, 8).permute(2, 1, 0, 3).reshape(32, 4, 8)
    assert torch.equal(got, want)


def test_host_topk_route_fits_qwen4_router_or_takes_the_split_path(tmp_path):
    """E=256, top_k=8 for M=1..4096: the fused route either fits 64 KiB of LDS or yields to the split path."""
    out = _run_host(tmp_path, "tests/csrc/rdna_topk_route_qwen4.cpp", 256, 8, 4096)
    assert out.strip().splitlines()[-1] == "PASS", out


# ---------------------------------------------------------------------------
# Live RDNA parity (celestia gfx1201 / void gfx1151); skipped on any other host
# ---------------------------------------------------------------------------

def _live_rdna():
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    arch = probed_platform_token(0, torch)
    if arch not in SUPPORTED_RDNA_ARCHS:
        pytest.skip(f"requires live ROCm gfx1151 or gfx1201, got {arch}")
    return torch.device("cuda:0")


def _sorted_twin(unit, codes, init, family):
    """The same weights with columns stored in rate order, which packs one rate per 16-column group."""
    order = sorted(range(unit.cols), key=lambda c: unit.rep.rates[c])
    rates = [unit.rep.rates[c] for c in order]
    twin, _, _ = channel_unit(unit.rows, rates, family=family, start=True, seed=0, device=unit.scale.device)
    from window_pack_reference import pack_bitstream

    rep = pack_bitstream(codes[:, order].int(), rates)
    rep = replace(rep, words=rep.words.to(unit.scale.device), perm=rep.perm.to(unit.scale.device),
                  runs=rep.runs.to(unit.scale.device))
    twin = replace(twin, rep=rep, table=unit.table, scale=unit.scale, codes_of_state=unit.codes_of_state,
                   native=unit.native, initial_state=init[order].int().to(unit.scale.device), row_offset=1)
    return twin, torch.tensor(order, device=unit.scale.device)


@pytest.mark.parametrize("family,two_term", [("value", False), ("e4m3", False), ("e4m3", True)])
@pytest.mark.parametrize("q256", FRACTIONAL + WIDE_FRACTIONAL)
def test_live_column_permuted_dense_equals_its_sorted_twin_bitwise(family, two_term, q256):
    """A column-permuted slot reads the activations its sorted twin reads at the same WMMA positions."""
    device = _live_rdna()
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_bf16

    if q256 > 2048 and family != "value":
        pytest.skip("rates above 8 are a BF16 dense lane")
    rates = schedule(q256, 128)
    unit, codes, init = channel_unit(96, rates, family=family, start=True, seed=q256, device=device)
    twin, order = _sorted_twin(unit, codes, init, family)
    stack, twin_stack = repack_unit(unit, family), repack_unit(twin, family)
    stack = type(stack)(stack.wire.to(device), stack.tables.to(device), stack.scales.to(device))
    twin_stack = type(twin_stack)(twin_stack.wire.to(device), twin_stack.tables.to(device),
                                  twin_stack.scales.to(device))
    gen = torch.Generator().manual_seed(1)
    for m in (1, 5, 33, 130):
        x = torch.randn((m, 128), generator=gen).to(torch.bfloat16).to(device)
        xs = x[:, order].contiguous()
        if family == "value":
            got, want = rdna_regdirect_bf16.dense(x, stack), rdna_regdirect_bf16.dense(xs, twin_stack)
        elif two_term:
            xh, sh, xl, sl = rdna_quant.e4m3_per_row_unfloored_t2(x)
            yh, th, yl, tl = rdna_quant.e4m3_per_row_unfloored_t2(xs)
            got = rdna_regdirect.forward(stack.wire, stack.tables, stack.scales, xh, sh, x_lo=xl, a_scale_lo=sl)
            want = rdna_regdirect.forward(twin_stack.wire, twin_stack.tables, twin_stack.scales, yh, th,
                                          x_lo=yl, a_scale_lo=tl)
        else:
            # Per-token quantisation does not depend on column order.
            xq, a = rdna_quant.fp8_per_token_dynamic(x)
            yq, b = rdna_quant.fp8_per_token_dynamic(xs)
            got = rdna_regdirect.forward(stack.wire, stack.tables, stack.scales, xq, a)
            want = rdna_regdirect.forward(twin_stack.wire, twin_stack.tables, twin_stack.scales, yq, b)
        assert torch.equal(got, want), (family, two_term, q256, m)


@pytest.mark.parametrize("q256", WIDE + WIDE_FRACTIONAL + (1024,))
def test_live_bf16_dense_wide_rates_dump_and_wmma_oracle(q256):
    """Device decode equals the recurrence. The product equals the exact dot on gfx1201 and lies in the
    shared gfx1151.wmma.ones_complement.v1 bounds on gfx1151 (tests/_rdna_wmma_bounds.py)."""
    device = _live_rdna()
    from tessera import rdna_regdirect_bf16
    from tessera.rdna_quant import probed_platform_token
    from _rdna_wmma_bounds import negative_zero_mask, wmma_bounds

    arch = probed_platform_token(0, torch)
    rates = schedule(q256, 128)
    unit, codes, init = channel_unit(96, rates, family="value", start=True, seed=q256, device=device)
    # Sixteenths in [-0.5, 0.5] times integers in [-3, 3]: every product and every sum is exact in FP32.
    gen = torch.Generator().manual_seed(q256)
    table = (torch.randint(-8, 9, (1 << unit.window_bits,), generator=gen) / 16).to(torch.bfloat16)
    unit = replace(unit, table=table.to(device))
    stack = rdna_regdirect_bf16.repack_bf16_unit(unit, device=device)
    want_bits = expected_values(unit, codes, init)
    assert torch.equal(rdna_regdirect_bf16.dump(stack)[0, 0].cpu().view(torch.int16), want_bits)
    w = want_bits.view(torch.bfloat16).float()
    scales = unit.scale.cpu()
    for m in (1, 7, 64, 130):
        x = (torch.arange(m * 128).view(m, 128) % 7 - 3).to(torch.bfloat16)
        got = rdna_regdirect_bf16.dense(x.to(device), stack).cpu()
        acts = x.float()
        dot = acts @ w.T
        lo, hi = wmma_bounds(arch, dot, acts.abs() @ w.abs().T, negative_zero_mask(acts, w.T), 128)
        low, high = (lo * scales).bfloat16(), (hi * scales).bfloat16()
        if torch.equal(low, high):
            assert torch.equal(got, low), (q256, m)
        else:
            assert ((low <= got) & (got <= high)).all(), (q256, m)


@pytest.mark.parametrize("strata", sorted(STRATA))
@pytest.mark.parametrize("family,two_term", [("value", False), ("e4m3", False), ("e4m3", True)])
def test_live_routed_strata_equal_per_expert_dense(family, two_term, strata):
    """Each routed token's output equals the dense projections of its own stored expert."""
    device = _live_rdna()
    from tessera.serving import rdna_window_dispatch as rd_win

    gate, up, down, _ = _strata_units(family, strata)
    move = lambda u: replace(u, rep=replace(u.rep, words=u.rep.words.to(device), perm=u.rep.perm.to(device),
                                            runs=u.rep.runs.to(device)),
                             table=u.table.to(device), scale=u.scale.to(device),
                             codes_of_state=None if u.codes_of_state is None else u.codes_of_state.to(device),
                             native=None if u.native is None else u.native.to(device),
                             initial_state=u.initial_state.to(device))
    gate, up, down = ([move(u) for u in units] for units in (gate, up, down))
    owner = rd_win.prepare_rdna_window_moe_from_units(gate, up, down, family=family, device=device,
                                                      two_term=two_term)
    experts = len(gate)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn((9, 128), generator=gen).to(torch.bfloat16).to(device)
    ids = torch.tensor([[e % experts, (e + 1) % experts] for e in range(9)], dtype=torch.int32, device=device)
    rw = torch.full((9, 2), 0.5, dtype=torch.float32, device=device)
    got = owner(x, ids, rw)
    single = [owner(x, torch.full((9, 1), e, dtype=torch.int32, device=device),
                    torch.ones((9, 1), dtype=torch.float32, device=device)) for e in range(experts)]
    # A route's output and its sum depend only on its token and expert (the K partition depends only on
    # rows and groups), and halving commutes with BF16 rounding, so the two-route sum is exact.
    for t in range(9):
        want = 0.5 * single[int(ids[t, 0])][t].float() + 0.5 * single[int(ids[t, 1])][t].float()
        assert torch.equal(got[t], want.to(torch.bfloat16)), (family, two_term, strata, t)


@pytest.mark.parametrize("scoring", ("softmax", "sigmoid"))
def test_live_qwen4_topk_route_e256_k8_matches_the_reference_tables(scoring):
    """The fused router or its split path gives the reference tables at every M of the Qwen4 router."""
    device = _live_rdna()
    from tessera import rdna_regdirect_bf16
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    gen = torch.Generator().manual_seed(4)
    inverse = torch.randperm(256, generator=gen).to(torch.int32)
    for m in (1, 17, 1343, 1344, 4096):
        logits = torch.randn((m, 256), generator=gen).to(device)
        for inv in (None, inverse.to(device)):
            options = dict(top_k=8, scoring_func=scoring, renormalize=scoring == "softmax",
                           routed_scaling_factor=2.5, expert_inverse=inv)
            got = rdna_regdirect_bf16.topk_route(logits, **options)
            want = _rdna_topk_route_planes(logits, **options)
            assert got.routes == 8 * m
            assert torch.equal(got.offsets, want[0]), (m, scoring)
            assert torch.equal(got.flat_sorted, want[1]), (m, scoring)
            assert torch.equal(got.rw_sorted, want[2]), (m, scoring)
