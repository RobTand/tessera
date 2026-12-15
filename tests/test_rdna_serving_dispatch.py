"""Fail-closed RDNA register-direct serving dispatch tests (#2403)."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _live_rdna():
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS, probed_platform_token

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    arch = probed_platform_token(0, torch)
    if arch not in SUPPORTED_RDNA_ARCHS:
        pytest.skip(f"requires live ROCm gfx1151 or gfx1201, got {arch}")
    return arch


def _stub_rdna_device(monkeypatch, arch="gfx1201"):
    from tessera.serving import backend as backend_mod

    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    monkeypatch.setattr(backend_mod, "probed_platform_token", lambda device=0, torch=None: arch)


def _pack_rep(codes, rates, device):
    from window_pack_reference import pack_bitstream

    rep = pack_bitstream(codes, rates)
    return replace(
        rep,
        words=rep.words.to(device).contiguous(),
        perm=rep.perm.to(device).contiguous(),
        runs=rep.runs.to(device).contiguous(),
    )


def _make_channel_unit(rows=64, cols=64, *, family="value", rates=None, window_bits=12,
                       row_offset=0, seed=11, device="cpu"):
    from tessera.alphabet import grid_for_name
    from tessera.bf16_route import window_table_values
    from tessera.kernel_window_gemv import WindowGemvUnit, default_plan

    gen = torch.Generator().manual_seed(seed)
    rates = tuple(rates) if rates is not None else (4,) * cols
    codes = torch.empty((rows, cols), dtype=torch.int32)
    for col, rate in enumerate(rates):
        codes[:, col] = torch.randint(0, 1 << rate, (rows,), generator=gen, dtype=torch.int32)
    rep = _pack_rep(codes, rates, device)
    state_count = 1 << window_bits
    if family == "value":
        # Bounded finite BF16 table values so gate*up SwiGLU never overflows FP32 to NaN/Inf.
        table = (torch.randn((state_count,), generator=gen, dtype=torch.bfloat16) * 0.25).to(device=device).contiguous()
        codes_of_state = None
        native = None
    else:
        grid = grid_for_name("E4M3")
        w_codes = torch.randint(0, len(grid.native), (state_count,), generator=gen, dtype=torch.int64)
        native = torch.tensor(grid.native, dtype=torch.uint8, device=device)
        table = native.view(torch.float8_e4m3fn).float()[w_codes.to(device)].to(torch.bfloat16).contiguous()
        codes_of_state = w_codes.to(device=device, dtype=torch.uint8).contiguous()
    scale = (0.25 + torch.rand((rows,), generator=gen, dtype=torch.float32)).to(device).contiguous()
    init = (torch.randint(0, state_count, (cols,), generator=gen, dtype=torch.int32).to(device)
            if row_offset else torch.zeros((cols,), dtype=torch.int32, device=device))
    plan = default_plan(rep.rows, rep.cols, 1, table_dtype=torch.bfloat16, window_bits=window_bits)
    return WindowGemvUnit(
        rep=rep, table=table, scale=scale, window_bits=window_bits, plan=plan,
        codes_of_state=codes_of_state, native=native, family=family,
        initial_state=init, row_offset=row_offset,
    )


def _make_lut_unit(rows=64, cols=64, *, rates=None, window_bits=12, row_offset=0,
                   global_scale=0.5, seed=23, device="cpu", half=16):
    from tessera.compact_prep import WindowLutUnit
    from tessera.lane_planes import pack_scale_nibbles

    gen = torch.Generator().manual_seed(seed)
    rates = tuple(rates) if rates is not None else (4,) * cols
    code_rows = rows // 2
    codes_body = torch.empty((code_rows, cols), dtype=torch.uint8)
    for col, rate in enumerate(rates):
        codes_body[:, col] = torch.randint(0, 1 << rate, (code_rows,), generator=gen, dtype=torch.uint8)
    rep = _pack_rep(codes_body, rates, device)
    state_count = 1 << window_bits
    # Even-row high nibble, odd-row low nibble (each nibble in 0..15).
    table_codes = torch.randint(0, 256, (state_count,), generator=gen, dtype=torch.uint8).to(device)
    idx = torch.randint(0, 16, (rows, cols // half), generator=gen, dtype=torch.int64)
    scale_plane = pack_scale_nibbles(idx, rows, cols, half).to(device).contiguous()
    # Finite positive UE4M3 LUT entries (0x20..0x48 avoid zero/subnormal extremes and NaN 0x7f).
    scale_lut = torch.randint(0x20, 0x48, (16,), generator=gen, dtype=torch.uint8).to(device)
    init = (torch.randint(0, state_count, (cols,), generator=gen, dtype=torch.int32).to(device)
            if row_offset else torch.zeros((cols,), dtype=torch.int32, device=device))
    return WindowLutUnit(
        rep=rep, codes=table_codes, scale_plane=scale_plane, scale_lut=scale_lut,
        global_scale=float(global_scale), window_bits=window_bits,
        rows=rows, cols=cols, arity=2, half=half, initial_state=init, row_offset=row_offset,
    )


def _make_packed_moe_bundles(family, *, experts=3, hidden=64, inter=64,
                             rates_gu=None, rates_dn=None, row_offset=0, device="cpu", one_table=False, half=16):
    """Packed bundles of random units; ``one_table`` gives every unit the first gate unit's table."""
    from dataclasses import replace

    from tessera.native_window_moe import PackedWindowMoeBundles, WindowUnitAxis
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    make = (lambda r, c, **kw: _make_lut_unit(r, c, half=half, **kw)) if family == "e2m1" else (
        lambda r, c, **kw: _make_channel_unit(r, c, family=family, **kw)
    )
    w13 = WindowUnitAxis(experts, ("gate_proj", "up_proj"), family=family)
    w2 = WindowUnitAxis(experts, ("down_proj",), family=family)
    gate_units, up_units, down_units = [], [], []
    for e in range(experts):
        r_gu = rates_gu[e] if rates_gu is not None else (4,) * hidden
        r_dn = rates_dn[e] if rates_dn is not None else (4,) * inter
        g = make(inter, hidden, rates=r_gu, row_offset=row_offset, seed=100 + 10 * e, device=device)
        u = make(inter, hidden, rates=r_gu, row_offset=row_offset, seed=101 + 10 * e, device=device)
        d = make(hidden, inter, rates=r_dn, row_offset=row_offset, seed=102 + 10 * e, device=device)
        if one_table:
            fields = ("codes",) if family == "e2m1" else ("table", "codes_of_state", "native")
            ref = gate_units[0] if gate_units else g
            g, u, d = (replace(v, **{f: getattr(ref, f) for f in fields}) for v in (g, u, d))
        w13.put("gate_proj", e, g)
        w13.put("up_proj", e, u)
        w2.put("down_proj", e, d)
        gate_units.append(g)
        up_units.append(u)
        down_units.append(d)
    soa13 = w13.finish()
    soa2 = w2.finish()

    def wrap(slot):
        extra = {}
        if family == "e2m1":
            extra = dict(
                scale_plane_all=slot["scale_plane"], half=slot["half"],
                scale_lut_all=slot["scale_lut"],
                global_all=slot["global_scale"],
            )
        return prepare_grouped_window_gemm_from_soa(
            words_all=slot["words"], table_all=slot["table"],
            codes_all=slot["codes"], native_all=slot["native"],
            scale_all=slot["scale"], runs_all=slot["runs"],
            init_all=slot["init"], has_init=slot["has_init"],
            word_off=slot["word_off"], tile_words=slot["tile_words"],
            total_words=slot["total_words"], run_off=slot["run_off"],
            perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"],
            experts=experts, window_bits=slot["window_bits"], family=family,
            word_layout=str(slot.get("word_layout", "legacy")), **extra,
        )

    classes = [{"start": 0, "end": experts, "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    bundles = PackedWindowMoeBundles(
        gate=wrap(soa13["gate_proj"]),
        up=wrap(soa13["up_proj"]),
        down=wrap(soa2["down_proj"]),
        family=family,
        expert_classes=classes,
    )
    return bundles, gate_units, up_units, down_units


# --------------------------------------------------------------------------
# Launch-spec, platform filter, and telemetry registry invariants
# --------------------------------------------------------------------------

def test_rdna_launch_spec_and_platform_filter():
    from tessera.e4m3_operands import decoder_matches_platform
    from tessera.rdna_quant import SUPPORTED_RDNA_ARCHS
    from tessera.rdna_regdirect_launch import (
        RDNA_DENSE_A4_BF16_PAIR, RDNA_ROUTED_A4_BF16_PAIR,
        RDNA_DENSE_A4_PAIR, RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR,
        RDNA_REGDIRECT_A4_MODULE_PREFIX, RDNA_REGDIRECT_BF16_MODULE_PREFIX,
        RDNA_REGDIRECT_DECODERS, RDNA_REGDIRECT_E4M3_MODULE_PREFIX, RDNA_REGDIRECT_PAIRS,
        RDNA_REGDIRECT_PLATFORMS, RDNA_ROUTED_A4_PAIR, RDNA_ROUTED_BF16_PAIR,
        RDNA_ROUTED_FP8_PAIR, RDNA_ROUTED_FP8_T2_PAIR,
    )
    from tessera.serving import bf16_route, dispatch_spec as spec, fp8_route, telemetry

    assert SUPPORTED_RDNA_ARCHS == RDNA_REGDIRECT_PLATFORMS == frozenset({"gfx1151", "gfx1201"})
    assert set(RDNA_REGDIRECT_PAIRS) == {(row["symbol"], row["decoder"]) for launches in spec.ROUTE_LAUNCHES.values()
                                           for row in launches if row["decoder"] in RDNA_REGDIRECT_DECODERS}
    assert RDNA_REGDIRECT_DECODERS <= telemetry.DECODERS
    experimental_a4 = {RDNA_DENSE_A4_BF16_PAIR, RDNA_ROUTED_A4_BF16_PAIR}
    assert not (set(RDNA_REGDIRECT_PAIRS) - experimental_a4) & spec.EXPERIMENTAL_LAUNCHES  # left at contract v82
    assert experimental_a4 <= spec.EXPERIMENTAL_LAUNCHES
    assert bf16_route.DENSE_RDNA_LAUNCH == RDNA_DENSE_BF16_PAIR
    assert bf16_route.DENSE_RDNA_LAUNCH in bf16_route.DENSE_LAUNCHES
    assert fp8_route.DENSE_RDNA_LAUNCH == RDNA_DENSE_FP8_PAIR
    assert fp8_route.DENSE_RDNA_T2_LAUNCH == RDNA_DENSE_FP8_T2_PAIR
    assert {fp8_route.DENSE_RDNA_LAUNCH, fp8_route.DENSE_RDNA_T2_LAUNCH} <= set(fp8_route.DENSE_LAUNCHES)

    for family, expected_pairs, expected_lane, contract in (
        (spec.TESSERA_BF16, {RDNA_DENSE_BF16_PAIR, RDNA_ROUTED_BF16_PAIR},
         RDNA_REGDIRECT_BF16_MODULE_PREFIX, spec.BF16_ACTIVATION_CONTRACT),
        (spec.TESSERA_FP8, {RDNA_DENSE_FP8_PAIR, RDNA_ROUTED_FP8_PAIR},
         RDNA_REGDIRECT_E4M3_MODULE_PREFIX, spec.FP8_ACTIVATION_CONTRACT),
        (spec.TESSERA_FP8, {RDNA_DENSE_FP8_T2_PAIR, RDNA_ROUTED_FP8_T2_PAIR},
         RDNA_REGDIRECT_E4M3_MODULE_PREFIX, spec.FP8_T2),
        (spec.TESSERA_NVFP4, {RDNA_DENSE_A4_PAIR, RDNA_ROUTED_A4_PAIR},
         RDNA_REGDIRECT_A4_MODULE_PREFIX, spec.NVFP4_ACTIVATION_CONTRACT),
        (spec.TESSERA_NVFP4, {RDNA_DENSE_A4_BF16_PAIR, RDNA_ROUTED_A4_BF16_PAIR},
         RDNA_REGDIRECT_A4_MODULE_PREFIX, spec.BF16_ACTIVATION_CONTRACT),
    ):
        rows = [row for row in spec.ROUTE_LAUNCHES[family]
                if (row["symbol"], row["decoder"]) in expected_pairs]
        assert len(rows) == len(expected_pairs)
        assert all(row["lane"] == expected_lane and row["activation_contract"] == contract for row in rows)
        for structure in (spec.STRUCTURE_DENSE, spec.STRUCTURE_ROUTED_MOE):
            if expected_pairs <= experimental_a4:
                assert not (spec.qualification_launch_pairs(
                    family, structure=structure, platform="gfx1201") & expected_pairs)
                assert spec.launch_pairs(
                    family, structure=structure, platform="gfx1201", include_experimental=True) & expected_pairs
            else:
                # Out of EXPERIMENTAL_LAUNCHES since contract v82: the gfx1201 cells name them.
                # Which platforms a cell may name them on is the receipts' question
                # (tests/test_gfx1201_v82_census.py), not this table's.
                assert spec.qualification_launch_pairs(family, structure=structure, platform="gfx1201") & expected_pairs

    for _sym, decoder in RDNA_REGDIRECT_PAIRS:
        for ok in ("gfx1151", "gfx1201", None, ""):
            assert decoder_matches_platform(decoder, ok) is True
        for bad in ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121", "gfx1100"):
            assert decoder_matches_platform(decoder, bad) is False


# --------------------------------------------------------------------------
# E4M3 wire repacking parity in rdna_regdirect
# --------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["value", "e4m3"])
def test_repack_unit_uses_byte_codes_and_preserves_fragment_planes(family):
    from torch.utils._python_dispatch import TorchDispatchMode
    from tessera.rdna_fragment_wire import repack_codes
    from tessera.rdna_regdirect import repack_e4m3_unit
    from tessera.rdna_regdirect_bf16 import repack_bf16_unit

    rows = 1200
    rates = (6,) * 16 + (4,) * 16 + (5,) * 16
    body = torch.arange(rows * len(rates)).reshape(rows, -1) % (1 << torch.tensor(rates))
    unit = _make_channel_unit(rows, len(rates), family=family, rates=rates, row_offset=64)
    unit = replace(unit, rep=_pack_rep(body, rates, "cpu"))
    expected = repack_codes(body, rates, projection_group="down", window_bits=unit.window_bits,
                            start_state=unit.initial_state)

    class CheckCodeStorage(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor) and result.dtype == torch.int32:
                assert result.numel() < body.numel(), "repack allocated a full int32 code plane"
            return result

    with CheckCodeStorage():
        stack = (repack_bf16_unit if family == "value" else repack_e4m3_unit)(unit)
    for actual, reference in zip(stack.wire.planes(), expected.planes(), strict=True):
        assert torch.equal(actual, reference)


def test_repack_e4m3_stack_matches_reference_decoder_with_row_cut_and_mixed_rates():
    from tessera.rdna_fragment_wire import decode_rdna_fragment
    from tessera.rdna_regdirect import (
        prepared_bytes, repack_e4m3_stack, repack_e4m3_unit, resident_bytes,
    )

    rates = (3,) * 16 + (5,) * 16 + (2,) * 16 + (4,) * 16
    unit_g = _make_channel_unit(64, 64, family="e4m3", rates=rates, row_offset=64, seed=41)
    unit_u = _make_channel_unit(64, 64, family="e4m3", rates=rates, row_offset=64, seed=42)
    single = repack_e4m3_unit(unit_g, device="cpu")
    pair = repack_e4m3_stack([(unit_g, unit_u)], device="cpu")

    assert prepared_bytes(single) == resident_bytes(
        64, rates, projection_group="down", window_bits=12, experts=1,
        table_experts=1, tables_per_expert=1,
    )
    assert prepared_bytes(pair) == resident_bytes(
        64, rates, projection_group="gate_up", window_bits=12, experts=1,
        table_experts=1, tables_per_expert=2,
    )

    decoded = decode_rdna_fragment(pair.wire, pair.tables)
    assert decoded.shape == (1, 2, 64, 64)
    from tessera.kernel_window_gemv import unpack_tile_words

    mask = (1 << 12) - 1
    for p, unit in enumerate((unit_g, unit_u)):
        codes = unpack_tile_words(unit.rep).cpu()
        table = unit.native[unit.codes_of_state.long()].cpu()
        state = unit.initial_state.cpu().to(torch.int64)
        want = torch.empty((64, 64), dtype=torch.uint8)
        for row in range(64):
            for col, rate in enumerate(rates):
                state[col] = ((state[col] << rate) | int(codes[row, col])) & mask
                want[row, col] = table[state[col]]
        assert torch.equal(decoded[0, p], want)
        assert torch.equal(pair.scales[0, p], unit.scale)


# --------------------------------------------------------------------------
# Fail-closed platform, eligibility, contract, and shape refusals
# --------------------------------------------------------------------------

def test_rdna_dispatch_fail_closed_platform_and_unit_refusals(monkeypatch):
    from tessera.serving import backend as backend_mod
    from tessera.serving import rdna_dispatch as rd

    assert rd.is_rdna_device(torch.device("cpu")) is False
    with pytest.raises(ValueError, match="ROCm"):
        rd.require_rdna_device(torch.device("cpu"), "layer")

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(backend_mod, "probed_platform_token", lambda device=0, torch=None: "sm_121")
    assert rd.is_rdna_device(torch.device("cuda:0")) is False
    with pytest.raises(ValueError, match="ROCm"):
        rd.require_rdna_device(torch.device("cuda:0"), "layer")

    _stub_rdna_device(monkeypatch, "gfx1100")
    assert rd.is_rdna_device(torch.device("cuda:0")) is False
    with pytest.raises(ValueError, match="gfx1151.*gfx1201.*gfx1100"):
        rd.require_rdna_device(torch.device("cuda:0"), "layer")

    # TESSERA_PLATFORM_TOKEN override must never unlock RDNA dispatch on a non-RDNA device.
    monkeypatch.setenv(backend_mod.PLATFORM_TOKEN_ENV, "gfx1201")
    with pytest.raises(ValueError, match="gfx1100"):
        rd.require_rdna_device(torch.device("cuda:0"), "layer")

    _stub_rdna_device(monkeypatch, "gfx1201")
    assert rd.is_rdna_device(torch.device("cuda:0")) is True
    assert rd.require_rdna_device(torch.device("cuda:0"), "layer") == "gfx1201"

    bad_rate_unit = _make_channel_unit(64, 64, family="value", rates=(9,) * 64)
    assert rd.rdna_unit_refusal(bad_rate_unit, family="value") is not None

    bad_group_unit = _make_channel_unit(64, 64, family="value", rates=(3, 4) * 32)
    assert rd.rdna_unit_refusal(bad_group_unit, family="value") is not None

    bad_cols_unit = _make_channel_unit(64, 24, family="value", rates=(4,) * 24)
    assert rd.rdna_unit_refusal(bad_cols_unit, family="value") is not None

    good_bf16 = _make_channel_unit(64, 64, family="value")
    assert rd.rdna_unit_refusal(good_bf16, family="value") is None

    good_a4 = _make_lut_unit(64, 64)
    assert rd.rdna_unit_refusal(good_a4, family="e2m1") is None
    bad_a4_rows = replace(good_a4, rows=63)
    assert rd.rdna_unit_refusal(bad_a4_rows, family="e2m1") is not None


def test_rdna_dispatch_refuses_invalid_contracts_and_two_term_w4a4(monkeypatch):
    from tessera.serving import rdna_dispatch as rd

    _stub_rdna_device(monkeypatch, "gfx1201")
    bf16_u = _make_channel_unit(64, 64, family="value")
    a4_u = _make_lut_unit(64, 64)

    with pytest.raises(ValueError, match="two-term"):
        rd.prepare_rdna_dense_module([("q", bf16_u)], family="value", device="cuda:0", two_term=True)
    with pytest.raises(ValueError, match="two-term"):
        rd.prepare_rdna_dense_module([("q", a4_u)], family="e2m1", device="cuda:0",
                                     two_term=True, input_global=1.0)
    with pytest.raises(ValueError, match="input_global"):
        rd.prepare_rdna_dense_module([("q", a4_u)], family="e2m1", device="cuda:0", input_global=None)
    with pytest.raises(ValueError, match="input_global"):
        rd.prepare_rdna_dense_module([("q", a4_u)], family="e2m1", device="cuda:0", input_global=-1.0)
    with pytest.raises(ValueError, match="input_global"):
        rd.prepare_rdna_dense_module([("q", bf16_u)], family="value", device="cuda:0", input_global=1.0)


def test_packed_moe_bundles_round_trip_to_resident_rdna_with_mixed_rates_and_init(monkeypatch):
    from tessera.rdna_fragment_wire import decode_rdna_fragment
    from tessera.rdna_fragment_wire_a4 import decode_a4_fragment
    from tessera.serving import rdna_dispatch as rd, rdna_target

    _stub_rdna_device(monkeypatch, "gfx1201")
    monkeypatch.setattr(rd, "_warm_rdna_extensions", lambda *args, **kwargs: None)

    rates_gu = [(3,) * 16 + (5,) * 16 + (2,) * 16 + (4,) * 16 for _ in range(2)]
    rates_dn = [(6,) * 16 + (2,) * 16 + (4,) * 16 + (3,) * 16 for _ in range(2)]
    for family, two_term, gs_kw in (
        ("value", False, {}),
        ("e4m3", False, {}),
        ("e4m3", True, {}),
        ("e2m1", False, {"gs13": 1.25, "gs2": 0.75}),
    ):
        bundles, g_units, u_units, d_units = _make_packed_moe_bundles(
            family, experts=2, hidden=64, inter=64,
            rates_gu=rates_gu, rates_dn=rates_dn, row_offset=64, device="cpu",
        )
        # Keep tensors on CPU while bypassing the CUDA device check for CPU-only parity.
        monkeypatch.setattr(rd, "require_rdna_device", lambda device, context: "gfx1201")
        monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, context: "gfx1201")
        owner = rd.prepare_rdna_moe_from_packed(bundles, two_term=two_term, **gs_kw)
        direct = rd.prepare_rdna_moe_from_units(
            g_units, u_units, d_units, family=family, device="cpu", two_term=two_term, **gs_kw,
        )
        assert owner.launch_pair == direct.launch_pair
        assert owner.resident_bytes() == direct.resident_bytes()
        assert dict(owner.named_tensors()).keys() == dict(direct.named_tensors()).keys()
        if family == "e2m1":
            assert torch.equal(decode_a4_fragment(owner.w13), decode_a4_fragment(direct.w13))
            assert torch.equal(decode_a4_fragment(owner.w2), decode_a4_fragment(direct.w2))
        elif family == "e4m3":
            assert torch.equal(decode_rdna_fragment(owner.w13.wire, owner.w13.tables),
                               decode_rdna_fragment(direct.w13.wire, direct.w13.tables))
            assert torch.equal(decode_rdna_fragment(owner.w2.wire, owner.w2.tables),
                               decode_rdna_fragment(direct.w2.wire, direct.w2.tables))
            assert torch.equal(owner.w13.scales, direct.w13.scales)
            assert torch.equal(owner.w2.scales, direct.w2.scales)
        else:
            from tessera.rdna_regdirect_bf16 import dump as dump_bf16

            assert torch.equal(dump_bf16(owner.w13), dump_bf16(direct.w13))
            assert torch.equal(dump_bf16(owner.w2), dump_bf16(direct.w2))
            assert torch.equal(owner.w13.scales, direct.w13.scales)
            assert torch.equal(owner.w2.scales, direct.w2.scales)


def test_empty_a4_dense_checks_seed_and_scale_tiles():
    from tessera.errors import GrammarError
    from tessera.rdna_regdirect_a4 import repack_a4_unit
    from tessera.serving import rdna_a4_dispatch as rd

    wire = repack_a4_unit(_make_lut_unit(130, 64))
    x = torch.empty(0, 64, dtype=torch.bfloat16)
    planes = [[t] for t in wire.planes()]
    assert rd._rdna_dense_e2m1(x, *planes, [130], [12], 1.).shape == (0, 130)
    for at, name in ((1, "seeds"), (6, "scale_plane")):
        bad = planes.copy()
        bad[at] = [planes[at][0][:, :1].repeat(1, 2, 1, 1, 1)]
        with pytest.raises(GrammarError, match=name):
            rd._rdna_dense_e2m1(x, *bad, [130], [12], 1.)


def test_rdna_custom_ops_fake_kernels_preserve_output_shapes_and_dtypes():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from tessera.serving import rdna_dispatch as rd

    u_bf16 = _make_channel_unit(64, 64, family="value")
    u_fp8 = _make_channel_unit(64, 64, family="e4m3")
    u_a4 = _make_lut_unit(64, 64)
    from tessera.rdna_regdirect import repack_e4m3_stack, repack_e4m3_unit
    from tessera.rdna_regdirect_a4 import repack_a4_stack, repack_a4_unit
    from tessera.rdna_regdirect_bf16 import repack_bf16_stack, repack_bf16_unit

    s_bf16 = repack_bf16_unit(u_bf16, device="cpu")
    s_fp8 = repack_e4m3_unit(u_fp8, device="cpu")
    s_a4 = repack_a4_unit(u_a4, device="cpu")
    m_bf16_gu = repack_bf16_stack([(u_bf16, u_bf16)], device="cpu")
    m_bf16_dn = repack_bf16_stack([u_bf16], device="cpu")
    m_fp8_gu = repack_e4m3_stack([(u_fp8, u_fp8)], device="cpu")
    m_fp8_dn = repack_e4m3_stack([u_fp8], device="cpu")
    m_a4_gu = repack_a4_stack([(u_a4, u_a4)], device="cpu")
    m_a4_dn = repack_a4_stack([(u_a4,)], device="cpu")

    with FakeTensorMode() as mode:
        x = mode.from_tensor(torch.empty((5, 64), dtype=torch.bfloat16))
        ids = mode.from_tensor(torch.zeros((5, 2), dtype=torch.int32))
        rw = mode.from_tensor(torch.ones((5, 2), dtype=torch.float32))
        shared = mode.from_tensor(torch.empty((5, 64), dtype=torch.bfloat16))

        def f_planes(tensors):
            return [mode.from_tensor(t) for t in tensors]

        y = rd._rdna_dense_bf16(
            x, *([t] for t in f_planes(s_bf16.wire.planes())),
            f_planes([s_bf16.tables]), f_planes([s_bf16.scales]), [64], [12],
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_dense_e4m3(
            x, None, *([t] for t in f_planes(s_fp8.wire.planes())),
            f_planes([s_fp8.tables]), f_planes([s_fp8.scales]), [64], [12],
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_dense_e4m3_t2(
            x, *([t] for t in f_planes(s_fp8.wire.planes())),
            f_planes([s_fp8.tables]), f_planes([s_fp8.scales]), [64], [12],
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_dense_e2m1(
            x, *([t] for t in f_planes(s_a4.planes())), [64], [12], 1.0,
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_routed_bf16(
            x, ids, rw, shared,
            f_planes((*m_bf16_gu.wire.planes(), m_bf16_gu.tables, m_bf16_gu.scales)),
            f_planes((*m_bf16_dn.wire.planes(), m_bf16_dn.tables, m_bf16_dn.scales)),
            64, 64, 12, 12, False, float("inf"),
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_routed_e4m3(
            x, ids, rw, shared,
            f_planes((*m_fp8_gu.wire.planes(), m_fp8_gu.tables, m_fp8_gu.scales)),
            f_planes((*m_fp8_dn.wire.planes(), m_fp8_dn.tables, m_fp8_dn.scales)),
            64, 64, 12, 12, False, float("inf"),
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_routed_e4m3_t2(
            x, ids, rw, shared,
            f_planes((*m_fp8_gu.wire.planes(), m_fp8_gu.tables, m_fp8_gu.scales)),
            f_planes((*m_fp8_dn.wire.planes(), m_fp8_dn.tables, m_fp8_dn.scales)),
            64, 64, 12, 12, False, float("inf"),
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = rd._rdna_routed_e2m1(
            x, ids, rw, shared,
            f_planes(m_a4_gu.planes()), f_planes(m_a4_dn.planes()),
            64, 64, 12, 12, 1.0, 1.0, False, float("inf"),
        )
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16

        y = torch.ops.tessera.rdna_regdirect_dense_e2m1_bf16(x, *([t] for t in f_planes(s_a4.planes())), [64], [12])
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16
        y = torch.ops.tessera.rdna_regdirect_routed_e2m1_bf16(
            x, ids, rw, shared, f_planes(m_a4_gu.planes()), f_planes(m_a4_dn.planes()),
            64, 64, 12, 12, False, float("inf"))
        assert y.shape == (5, 64) and y.dtype == torch.bfloat16


@pytest.mark.parametrize("family", ["bf16", "e4m3", "e2m1"])
def test_routed_ops_route_router_weights_without_a_copy(monkeypatch, family):
    """route() reads BF16 router weights in place; the native pack converts them to FP32."""
    from tessera import rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.serving import rdna_dispatch as rd

    class Routed(Exception):
        pass

    def route(expert_ids, routing_weights, experts):
        raise Routed(routing_weights)

    if family == "bf16":
        unit = _make_channel_unit(64, 64, family="value")
        w13 = rdna_regdirect_bf16.repack_bf16_stack([(unit, unit)], device="cpu")
        w2 = rdna_regdirect_bf16.repack_bf16_stack([unit], device="cpu")
        planes = ((*w13.wire.planes(), w13.tables, w13.scales), (*w2.wire.planes(), w2.tables, w2.scales))
        op, module, extra = rd._rdna_routed_bf16, rdna_regdirect_bf16, ()
    elif family == "e4m3":
        unit = _make_channel_unit(64, 64, family="e4m3")
        w13 = rdna_regdirect.repack_e4m3_stack([(unit, unit)], device="cpu")
        w2 = rdna_regdirect.repack_e4m3_stack([unit], device="cpu")
        planes = ((*w13.wire.planes(), w13.tables, w13.scales), (*w2.wire.planes(), w2.tables, w2.scales))
        op, module, extra = rd._rdna_routed_e4m3, rdna_regdirect, ()
    else:
        unit = _make_lut_unit(64, 64)
        planes = (rdna_regdirect_a4.repack_a4_stack([(unit, unit)], device="cpu").planes(),
                  rdna_regdirect_a4.repack_a4_stack([(unit,)], device="cpu").planes())
        op, module, extra = rd._rdna_routed_e2m1, rdna_regdirect_a4, (1.0, 1.0)
    monkeypatch.setattr(module, "route", route)
    weights = torch.rand((5, 2), dtype=torch.bfloat16)
    with pytest.raises(Routed) as routed:
        op(torch.zeros((5, 64), dtype=torch.bfloat16), torch.zeros((5, 2), dtype=torch.int32), weights, None,
           list(planes[0]), list(planes[1]), 64, 64, 12, 12, *extra, False, float("inf"))
    seen = routed.value.args[0]
    assert seen.dtype == torch.bfloat16 and seen.data_ptr() == weights.data_ptr()


def test_moe_route_regdirect_device_gate_admits_rdna_and_refuses_others(monkeypatch):
    from tessera.serving import backend as backend_mod, moe_route

    _stub_rdna_device(monkeypatch, "gfx1201")
    moe_route._require_regdirect_device(torch.device("cuda:0"), "layer")
    _stub_rdna_device(monkeypatch, "gfx1151")
    moe_route._require_regdirect_device(torch.device("cuda:0"), "layer")

    _stub_rdna_device(monkeypatch, "gfx1100")
    with pytest.raises(ValueError, match="gfx1100"):
        moe_route._require_regdirect_device(torch.device("cuda:0"), "layer")

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(backend_mod, "probed_platform_token", lambda device=0, torch=None: "sm_86")
    with pytest.raises(ValueError, match="sm_86"):
        moe_route._require_regdirect_device(torch.device("cuda:0"), "layer")


def test_native_window_dispatches_to_rdna_and_refuses_ineligible_t2(monkeypatch):
    from tessera.rdna_regdirect_launch import (
        RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR,
    )
    from tessera.serving import native_window as nw
    from tessera.serving import rdna_dispatch as rd, rdna_target
    from tessera.serving.scheme import TESSERA_BF16, TESSERA_FP8
    from tessera.serving.sharding import plan_shard

    _stub_rdna_device(monkeypatch, "gfx1201")
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: True)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, context: "gfx1201")
    monkeypatch.setattr(nw, "_warm_rdna_window_extensions", lambda *args, **kwargs: None)
    monkeypatch.setattr(nw, "_require_route_unit", lambda *args, **kwargs: None)

    for family, window_family, two_term, expected_pair in (
        (TESSERA_BF16, "value", False, RDNA_DENSE_BF16_PAIR),
        (TESSERA_FP8, "e4m3", False, RDNA_DENSE_FP8_PAIR),
        (TESSERA_FP8, "e4m3", True, RDNA_DENSE_FP8_T2_PAIR),
    ):
        u0 = _make_channel_unit(64, 64, family=window_family, seed=81)
        u1 = _make_channel_unit(64, 64, family=window_family, seed=82)
        units = {"q": u0, "k": u1}
        monkeypatch.setattr(
            nw, "prepare_window_compact",
            lambda wire, **kw: units[wire.name],
        )
        plan = plan_shard(
            "layer", roles=[("q", 64), ("k", 64)], columns=64,
            out_partitions=[64, 64], in_size=64, tp_rank=0, tp_size=1,
            input_size=64, output_size=128,
        )
        compact = [
            ("q", SimpleNamespace(name="q", metadata=SimpleNamespace())),
            ("k", SimpleNamespace(name="k", metadata=SimpleNamespace())),
        ]
        prepared = nw.prepare_dense_native_module(
            compact, plan, family=family, device="cpu", two_term=two_term,
        )
        assert prepared.lane == rd.LANE_RDNA_REGDIRECT
        assert prepared.launch_pair == expected_pair
        assert prepared.rows == 128 and prepared.columns == 64
        assert prepared.role_names == ("q", "k")
        assert prepared.packed_bytes() > 0

    # Rate > 8 on two-term RDNA dense FP8 must fail closed (never silently fall back).
    bad_u = _make_channel_unit(64, 64, family="e4m3", rates=(9,) * 64, seed=83)
    monkeypatch.setattr(nw, "prepare_window_compact", lambda wire, **kw: bad_u)
    plan1 = plan_shard(
        "layer", roles=[("q", 64)], columns=64,
        out_partitions=[64], in_size=64, tp_rank=0, tp_size=1,
        input_size=64, output_size=64,
    )
    compact1 = [("q", SimpleNamespace(name="q", metadata=SimpleNamespace()))]
    with pytest.raises(ValueError, match="two-term dense FP8"):
        nw.prepare_dense_native_module(compact1, plan1, family=TESSERA_FP8, device="cpu", two_term=True)


def test_a4_fragment_index_validation_caches_across_reconstructed_views_and_refuses_mutation(monkeypatch):
    from tessera.errors import GrammarError
    from tessera.rdna_fragment_wire_a4 import A4Fragment, repack_a4_unit
    from tessera import rdna_regdirect_a4 as a4

    unit = _make_lut_unit(64, 64, rates=(3,) * 16 + (5,) * 16 + (4,) * 16 + (2,) * 16, seed=91)
    frag = repack_a4_unit(unit, device="cpu")
    assert a4._wire(frag) == (1, 1, 4)

    # Reconstructing A4Fragment inside a custom op from the same validated planes
    # reuses the load-time index validation without invoking .tolist() host syncs.
    rebuilt = A4Fragment(*frag.planes(), frag.rows, frag.window_bits)
    with monkeypatch.context() as warm:
        warm.setattr(torch.Tensor, "tolist", lambda _: pytest.fail("a rebuilt fragment read indices on the host"))
        assert a4._wire(rebuilt) == (1, 1, 4)

    # Any in-place mutation bumps ._version and fails closed on re-validation.
    rebuilt.kperm[0, 0] = rebuilt.kperm[0, 1]
    rebuilt2 = A4Fragment(*rebuilt.planes(), rebuilt.rows, rebuilt.window_bits)
    with pytest.raises(GrammarError, match="kperm"):
        a4._wire(rebuilt2)


def test_moe_route_rdna_t2_stack_validation_admits_16col_and_refuses_fractional():
    from tessera.errors import GrammarError
    from tessera.serving import moe_route

    classes = [{"start": 0, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    moe_route._require_rdna_routed_t2_stack(64, 64, classes)

    with pytest.raises(GrammarError, match="multiples? of 16"):
        moe_route._require_rdna_routed_t2_stack(72, 64, classes)
    bad_frac = [{"start": 0, "end": 2, "q256": {"w13": [896, 896], "w2": [1024]}}]
    with pytest.raises(GrammarError, match="16-column group"):
        moe_route._require_rdna_routed_t2_stack(64, 64, bad_frac)
    bad_hi = [{"start": 0, "end": 2, "q256": {"w13": [2304, 2304], "w2": [1024]}}]
    with pytest.raises(GrammarError, match="1\\.\\.8"):
        moe_route._require_rdna_routed_t2_stack(64, 64, bad_hi)


@pytest.mark.parametrize("hip", [None, "7.1.0"], ids=["cuda", "hip"])
def test_routed_fp8_t2_loader_refuses_tp2_with_the_full_k_rule(monkeypatch, hip):
    """#2803: both routed FP8 T2 loaders refuse a K-sharded ``down`` with the
    shared rule's ValueError, scoped to the layer prefix, as the NVFP4 routed
    route and the export's ``--fit-tp-size`` do."""
    from tessera.metadata import FP8_T2
    from tessera.serving import moe_route
    from tessera.serving.scheme import MODE_RESIDENT, require_full_activation_k

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(moe_route, "_require_regdirect_device", lambda device, prefix: None)
    monkeypatch.delenv(moe_route.ENV_PIECE_MAJOR, raising=False)
    classes = [{"start": 0, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    declared = {"hidden_size": 256, "intermediate_size": 256, "expert_classes": classes}

    def check(tp_size):
        parallel = SimpleNamespace(tp_size=tp_size, use_ep=False, enable_eplb=False)
        moe = SimpleNamespace(device=None, moe_parallel_config=parallel)
        moe_route._require_regdirect_stack(declared, "m.experts", MODE_RESIDENT, moe, None)

    check(1)
    with pytest.raises(ValueError) as want:
        require_full_activation_k("m.experts", FP8_T2, True)
    with pytest.raises(ValueError) as got:
        check(2)
    assert type(got.value) is ValueError
    assert str(got.value) == str(want.value)


def test_rdna_quant_loader_uses_disjoint_declared_prefixes_and_refuses_unknown(monkeypatch, tmp_path):
    from torch.utils import cpp_extension
    from tessera import rdna_quant
    from tessera.serving import ext

    calls = []
    build_dir = tmp_path / f"rdna{ext.GUARDED_BUILD_SUFFIX}"
    build_dir.mkdir()
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *a, **k: str(build_dir))
    monkeypatch.setattr(cpp_extension, "load", lambda **kw: calls.append(kw) or SimpleNamespace(**kw))
    monkeypatch.setattr(rdna_quant, "ensure_toolchain_on_path", lambda _torch: None)
    monkeypatch.setattr(rdna_quant, "pin_build_arch", lambda _arch, _torch: None)
    rdna_quant._load.cache_clear()
    try:
        cases = (
            (("rdna_quant.cu", "rdna_quant.cuh"), ext.RDNA_QUANT_MODULE_PREFIX),
            (("rdna_regdirect.cu", "rdna_regdirect.cuh", "rdna_regdirect_common.cuh"),
             ext.RDNA_REGDIRECT_E4M3_MODULE_PREFIX),
            (("rdna_regdirect_bf16.cu", "rdna_regdirect_bf16.cuh", "rdna_regdirect_common.cuh"),
             ext.RDNA_REGDIRECT_BF16_MODULE_PREFIX),
            (("rdna_regdirect_a4.cu", "rdna_regdirect_a4.cuh", "rdna_regdirect_common.cuh", "rdna_quant.cuh"),
             ext.RDNA_REGDIRECT_A4_MODULE_PREFIX),
        )
        for sources, prefix in cases:
            out = rdna_quant._load("gfx1201", sources, ())
            assert out.name.startswith(f"{prefix}gfx1201_")
        with pytest.raises(ValueError, match="undeclared RDNA native source"):
            rdna_quant._load("gfx1201", ("rdna_window.cu",), ())
    finally:
        rdna_quant._load.cache_clear()


def _install_fake_vllm(monkeypatch):
    import sys
    import types

    class _FakeBase:
        def __init__(self, *args, **kwargs):
            if args:
                self.moe = args[0]

    linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    linear_mod.LinearMethodBase = _FakeBase
    param_mod = types.ModuleType("vllm.model_executor.parameter")
    param_mod.BasevLLMParameter = _FakeBase
    base_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.fused_moe_method_base")
    base_mod.FusedMoEMethodBase = _FakeBase
    cfg_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.config")
    cfg_mod.FusedMoEQuantConfig = SimpleNamespace(make=lambda **kw: SimpleNamespace(**kw))
    utils_mod = types.ModuleType("vllm.model_executor.utils")
    utils_mod.set_weight_attrs = lambda p, attrs: [setattr(p, k, v) for k, v in attrs.items()]
    for name, mod in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
        ("vllm.model_executor.parameter", param_mod),
        ("vllm.model_executor.layers", types.ModuleType("vllm.model_executor.layers")),
        ("vllm.model_executor.layers.linear", linear_mod),
        ("vllm.model_executor.layers.fused_moe", types.ModuleType("vllm.model_executor.layers.fused_moe")),
        ("vllm.model_executor.layers.fused_moe.fused_moe_method_base", base_mod),
        ("vllm.model_executor.layers.fused_moe.config", cfg_mod),
        ("vllm.model_executor.utils", utils_mod),
    ):
        if name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers",
                    "vllm.model_executor.layers.fused_moe"):
            mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)


def test_route_level_rdna_dense_branches_and_platform_backs_guards(monkeypatch):
    from tessera.rdna_regdirect_launch import (
        LANE_RDNA_REGDIRECT, RDNA_DENSE_A4_PAIR, RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR,
    )
    from tessera.serving import (
        bf16_route, fp8_route, native_ops, native_window, nvfp4_route, rdna_a4_dispatch, rdna_target,
    )
    from tessera.serving.ext import NativeKernelUnavailableError
    from tessera.serving.scheme import ROUTES, TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4
    from tessera.serving.sharding import plan_shard

    _install_fake_vllm(monkeypatch)

    # 1. fp8_route: RDNA dense still enforces _require_platform_backs before skipping vLLM ABI probe.
    # gfx1151 is the RDNA platform whose contract entry leaves E4M3 unbacked (gfx1201 backs it since v82).
    _stub_rdna_device(monkeypatch, "gfx1151")
    monkeypatch.setattr(native_ops, "_platform_token", lambda: "gfx1151")
    monkeypatch.setattr(native_ops, "_backend", lambda: "hip")
    monkeypatch.setattr(native_ops, "require_native_fp8_quant",
                        lambda ctx: pytest.fail("must not probe vLLM CUDA FP8 ABI on RDNA"))
    monkeypatch.setattr(native_ops, "require_native_fp4_quant",
                        lambda ctx: pytest.fail("must not probe vLLM CUDA FP4 ABI on RDNA"))
    monkeypatch.setattr(fp8_route, "parse_compact_blob_for_scheme", lambda *a, **k: [("q", SimpleNamespace())])
    monkeypatch.setattr(fp8_route, "validate_tessera_scheme", lambda s, p: s)
    monkeypatch.setattr(bf16_route, "validate_tessera_scheme", lambda s, p: s)
    monkeypatch.setattr(nvfp4_route, "validate_tessera_scheme", lambda s, p: s)

    seen_calls = []

    class _FakeRdnaDense:
        def __init__(self, pair):
            self.lane = LANE_RDNA_REGDIRECT
            self.lane_reason = None
            self.launch_pair = pair
            self.symbol, self.decoder = pair
            self.role_names = ("q",)
            self.decoded = None

        def row_scale(self):
            return torch.ones(8, dtype=torch.float32)

        def apply(self, x):
            seen_calls.append(("apply", tuple(x.shape), x.dtype, x.is_contiguous()))
            return torch.full((x.shape[0], 8), 2.0, dtype=torch.bfloat16)

    fake_fp8 = _FakeRdnaDense(RDNA_DENSE_FP8_PAIR)
    monkeypatch.setattr(fp8_route, "prepare_dense_native_module", lambda *a, **k: fake_fp8)

    fp8_act = ROUTES[TESSERA_FP8]["activation_contract"]
    bf16_act = ROUTES[TESSERA_BF16]["activation_contract"]
    nvfp4_act = ROUTES[TESSERA_NVFP4]["activation_contract"]

    fp8_method = fp8_route.build_tessera_fp8_method(
        {"family": TESSERA_FP8, "structure": "dense", "activation_contract": fp8_act,
         "columns": 16, "wire_bytes": 16}, "layer.fp8", "resident"
    )
    layer_fp8 = torch.nn.Module()
    layer_fp8.wire_bytes = torch.zeros(16, dtype=torch.uint8)
    layer_fp8.tessera_rows = 8
    layer_fp8.tessera_columns = 16
    layer_fp8.tessera_mode = "resident"
    layer_fp8.tessera_activation_contract = fp8_act
    layer_fp8.tessera_shard_plan = plan_shard(
        "layer.fp8", roles=[("q", 8)], columns=16, out_partitions=[8],
        in_size=16, tp_rank=0, tp_size=1, input_size=16, output_size=8,
    )
    with pytest.raises(NativeKernelUnavailableError, match="unbacked"):
        fp8_method.process_weights_after_loading(layer_fp8)

    # Once platform backing is admitted, fp8_route completes load without CUDA ABI probe and dispatches apply.
    backs = []
    monkeypatch.setattr(native_ops, "_require_platform_backs", lambda fam, ctx: backs.append(fam))
    fp8_method.process_weights_after_loading(layer_fp8)
    assert backs == ["TESSERA_E4M3_K1"]
    assert layer_fp8.tessera_lane == LANE_RDNA_REGDIRECT
    assert layer_fp8.tessera_decoder == RDNA_DENSE_FP8_PAIR[1]
    out_fp8 = fp8_method.apply(layer_fp8, torch.ones(3, 16, dtype=torch.bfloat16),
                               bias=torch.ones(8, dtype=torch.bfloat16))
    assert out_fp8.shape == (3, 8) and torch.equal(out_fp8, torch.full((3, 8), 3.0, dtype=torch.bfloat16))
    assert seen_calls[-1] == ("apply", (3, 16), torch.bfloat16, True)

    # 2. bf16_route: apply dispatches to RDNA prepared module with bias.
    bf16_method = bf16_route.build_tessera_bf16_method(
        {"family": TESSERA_BF16, "structure": "dense", "activation_contract": bf16_act,
         "rows": 8, "columns": 16, "wire_bytes": 16}, "layer.bf16", "resident"
    )
    layer_bf16 = torch.nn.Module()
    layer_bf16.tessera_native = _FakeRdnaDense(RDNA_DENSE_BF16_PAIR)
    layer_bf16.tessera_rows = 8
    layer_bf16.tessera_columns = 16
    layer_bf16.tessera_mode = "resident"
    layer_bf16.tessera_activation_contract = bf16_act
    out_bf16 = bf16_method.apply(layer_bf16, torch.ones(2, 16, dtype=torch.bfloat16),
                                 bias=torch.full((8,), 0.5, dtype=torch.bfloat16))
    assert out_bf16.shape == (2, 8) and torch.equal(out_bf16, torch.full((2, 8), 2.5, dtype=torch.bfloat16))

    # 3. nvfp4_route: enforces _require_platform_backs on RDNA, builds PreparedRdnaA4DenseModule, and applies it.
    fake_a4 = _FakeRdnaDense(RDNA_DENSE_A4_PAIR)

    def _make_nvfp4_layer():
        layer = torch.nn.Module()
        layer.wire_bytes = torch.zeros(16, dtype=torch.uint8)
        layer.register_parameter("trellis_input_global_scale", torch.nn.Parameter(torch.tensor([1.25]), requires_grad=False))
        layer.tessera_rows = 8
        layer.tessera_columns = 16
        layer.tessera_mode = "resident"
        layer.tessera_activation_contract = nvfp4_act
        layer.tessera_shard_plan = plan_shard(
            "layer.nvfp4", roles=[("q", 8)], columns=16, out_partitions=[8],
            in_size=16, tp_rank=0, tp_size=1, input_size=16, output_size=8,
        )
        return layer

    nvfp4_method = nvfp4_route.build_tessera_nvfp4_method(
        {"family": TESSERA_NVFP4, "structure": "dense", "activation_contract": nvfp4_act,
         "rows": 8, "columns": 16, "wire_bytes": 16}, "layer.nvfp4", "resident"
    )
    # Restore real _require_platform_backs to prove an unbacked RDNA platform (gfx1151) refuses
    # inside nvfp4_route.
    monkeypatch.undo()
    _install_fake_vllm(monkeypatch)
    _stub_rdna_device(monkeypatch, "gfx1151")
    monkeypatch.setattr(native_ops, "_platform_token", lambda: "gfx1151")
    monkeypatch.setattr(native_ops, "_backend", lambda: "hip")
    monkeypatch.setattr(native_ops, "require_native_fp4_quant",
                        lambda ctx: pytest.fail("must not probe vLLM CUDA FP4 ABI on RDNA"))
    monkeypatch.setattr(nvfp4_route, "parse_compact_blob_for_scheme",
                        lambda *a, **k: [("q", SimpleNamespace(name="q"))])
    monkeypatch.setattr("tessera.compact_prep.prepare_window_lut_compact", lambda member, **kw: member)
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: True)
    monkeypatch.setattr(rdna_a4_dispatch, "prepare_rdna_a4_dense", lambda *a, **k: fake_a4)
    with pytest.raises(NativeKernelUnavailableError, match="unbacked"):
        nvfp4_method.process_weights_after_loading(_make_nvfp4_layer())

    backs_a4 = []
    monkeypatch.setattr(native_ops, "_require_platform_backs", lambda fam, ctx: backs_a4.append(fam))
    layer_a4 = _make_nvfp4_layer()
    nvfp4_method.process_weights_after_loading(layer_a4)
    assert backs_a4 == ["TESSERA_E2M1_K2"]
    assert layer_a4.tessera_a4_roles is fake_a4
    assert (layer_a4.tessera_symbol, layer_a4.tessera_decoder) == RDNA_DENSE_A4_PAIR
    out_a4 = nvfp4_method.apply(layer_a4, torch.ones(2, 16, dtype=torch.bfloat16))
    assert out_a4.shape == (2, 8) and torch.equal(out_a4, torch.full((2, 8), 2.0, dtype=torch.bfloat16))


def test_route_level_rdna_moe_intake_refusals_and_dispatch_wiring(monkeypatch):
    from tessera.metadata import FP8_T2, REGDIRECT_LIBRARY, routed_native_library
    from tessera.serving import (
        backend as backend_mod, flags, moe_route, nvfp4_moe_route,
        rdna_a4_dispatch, rdna_target, rdna_window_dispatch,
    )

    _stub_rdna_device(monkeypatch, "gfx1201")
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: True)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, ctx="": "gfx1201")

    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(
        moe_route, "expert_role_declarations",
        lambda group, expert, logical=None, stack=None: [SimpleNamespace()],
    )
    monkeypatch.setattr(moe_route, "_compact_expert_units", lambda *a, **k: ("gate_proj", SimpleNamespace(rep=None)))

    flags.reset_for_tests(moe_route.ENV_PIECE_MAJOR)
    try:
        # Explicit piece-major request refuses on RDNA.
        bad_pm = object.__new__(moe_route._RankLocalPackedIntake)
        bad_pm.declared = {
            "expert_ids": [0],
            "activation_contract": "e4m3_per_token_dynamic",
            "source_target": "experts",
        }
        bad_pm.target = "experts"
        bad_pm.routed_family = "e4m3"
        bad_pm.native_library = routed_native_library("TESSERA_FP8", {}, "experts")
        bad_pm._has_loaded = False
        bad_pm._piece_major = True
        monkeypatch.setenv(moe_route.ENV_PIECE_MAJOR, "1")
        with pytest.raises(ValueError, match="not supported with RDNA"):
            bad_pm.load("w13", 0, 0, torch.zeros(4, dtype=torch.uint8), device="cuda:0")

        # Every grammar-valid native_library from routed_native_library loads cleanly on RDNA
        # with _piece_major cleared (including BF16 "value", FP8 T1 "e4m3mma"/"e4m3", FP8 T2).
        monkeypatch.delenv(moe_route.ENV_PIECE_MAJOR)
        flags.reset_for_tests(moe_route.ENV_PIECE_MAJOR)
        for family, routed_family, fields in (
            ("TESSERA_BF16", "value", {}),
            ("TESSERA_FP8", "e4m3", {}),
            ("TESSERA_FP8", "e4m3", {"native_library": "e4m3"}),
            ("TESSERA_FP8", "e4m3", {"activation_contract": FP8_T2, "native_library": REGDIRECT_LIBRARY}),
        ):
            intake = object.__new__(moe_route._RankLocalPackedIntake)
            intake.declared = {
                "expert_ids": [0],
                "activation_contract": fields.get("activation_contract", "e4m3_per_token_dynamic"),
                "groups": {"w13": {}},
                "source_target": "experts",
            }
            intake.target = "experts"
            intake.routed_family = routed_family
            intake.native_library = routed_native_library(family, fields, "experts")
            intake._has_loaded = False
            intake._piece_major = True
            intake.plans = {"w13": SimpleNamespace()}
            intake._scratch = {}
            recorded = []
            intake.axis = {"w13": SimpleNamespace(put=lambda name, exp, unit: recorded.append((name, exp)))}
            intake.load("w13", 0, 0, torch.zeros(4, dtype=torch.uint8), device="cuda:0")
            assert intake._piece_major is False
            assert intake._has_loaded is True
            assert recorded == [("gate_proj", 0)]
    finally:
        flags.reset_for_tests(moe_route.ENV_PIECE_MAJOR)

    # Exercise moe_route and nvfp4_moe_route process_weights_after_loading RDNA branches.
    _install_fake_vllm(monkeypatch)
    monkeypatch.setattr(backend_mod, "require_platform_backs", lambda *a, **k: None)

    moe_cfg = SimpleNamespace(
        has_bias=False, is_act_and_mul=True, experts_per_token=2, num_experts=1,
        moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0, ep_size=1, ep_rank=0),
    )
    fake_layer = torch.nn.Module()
    fake_layer.moe_config = moe_cfg
    fake_layer.activation = "silu"

    # moe_route process_weights_after_loading -> ResidentRdnaWindowMoE on RDNA.
    monkeypatch.setattr(moe_route, "validate_tessera_moe_scheme", lambda s, p: {
        "family": "TESSERA_BF16", "activation_contract": "bf16_unquantized", "structure": "routed_moe",
        "experts": 1, "expert_ids": [0], "native_library": None,
        "groups": {"w13": {"wire_stride": 8}, "w2": {"wire_stride": 8}},
        "expert_classes": [{"start": 0, "end": 1, "q256": {"w13": [1024, 1024], "w2": [1024]}}],
    })
    monkeypatch.setattr(moe_route, "require_activation_execution", lambda *a, **k: None)
    monkeypatch.setattr(moe_route, "_bind_module_prefix", lambda *a, **k: None)
    moe_method = moe_route.build_tessera_moe_method({}, "model.layers.0.mlp.experts", "resident", fake_layer)
    sentinel_win = SimpleNamespace(
        launch_pair=("tessera::rdna_regdirect_routed_bf16", "native_rdna_regdirect_routed_bf16"),
        device=torch.device("cpu"),
    )
    seen_win = []
    monkeypatch.setattr(rdna_window_dispatch, "prepare_rdna_window_moe_from_packed",
                        lambda packed, **kw: seen_win.append((packed, kw)) or sentinel_win)
    moe_method._research_phase = "loading"
    moe_method._w13_len = torch.zeros(1, 2, dtype=torch.long)
    moe_method._w2_len = torch.zeros(1, dtype=torch.long)
    fake_layer.w13_wire = torch.empty(0, dtype=torch.uint8)
    fake_layer.w2_wire = torch.empty(0, dtype=torch.uint8)
    fake_packed = SimpleNamespace(device=cuda_dev, family="value")
    moe_method._rank_local_intake = SimpleNamespace(finish=lambda *a: fake_packed)
    moe_method.process_weights_after_loading(fake_layer)
    assert moe_method._native is sentinel_win and moe_method._packed is sentinel_win
    assert fake_layer.tessera_decoder == "native_rdna_regdirect_routed_bf16"
    assert len(seen_win) == 1 and seen_win[0][1]["two_term"] is False and callable(seen_win[0][1]["warm"])

    # nvfp4_moe_route process_weights_after_loading -> ResidentRdnaA4MoE (T1) and refusal (T2).
    from tessera.serving.scheme import ROUTES, TESSERA_NVFP4
    nvfp4_act = ROUTES[TESSERA_NVFP4]["activation_contract"]
    monkeypatch.setattr(nvfp4_moe_route, "validate_tessera_moe_scheme", lambda s, p: {
        "family": "TESSERA_NVFP4", "activation_contract": s["activation_contract"], "structure": "routed_moe",
        "experts": 1, "expert_ids": [0], "native_library": None, "hidden_size": 64, "intermediate_size": 64,
        "groups": {"w13": {"wire_stride": 8, "rows": 128, "cols": 64},
                   "w2": {"wire_stride": 8, "rows": 64, "cols": 64}},
        "expert_classes": [{"start": 0, "end": 1, "q256": {"w13": [1024, 1024], "w2": [1024]}}],
    })
    monkeypatch.setattr(nvfp4_moe_route, "_bind_module_prefix", lambda *a, **k: None)
    monkeypatch.setattr(nvfp4_moe_route, "validate_moe_wire_lengths", lambda *a, **k: None)
    monkeypatch.setattr(nvfp4_moe_route, "_window_bundles",
                        lambda *a, **k: SimpleNamespace(device=cuda_dev, family="e2m1"))
    monkeypatch.setattr(nvfp4_moe_route, "_static_input_global", lambda scales, dev: float(scales.reshape(-1)[0]))
    sentinel_a4 = SimpleNamespace(launch_pair=("tessera::rdna_regdirect_routed_e2m1", "native_rdna_regdirect_routed_e2m1"))
    seen_a4 = []
    monkeypatch.setattr(rdna_a4_dispatch, "prepare_rdna_a4_moe_from_packed",
                        lambda bundles, **kw: seen_a4.append((bundles, kw)) or sentinel_a4)
    a4_method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(
        {"activation_contract": nvfp4_act}, "model.layers.0.mlp.experts", "resident", fake_layer,
    )
    a4_layer = torch.nn.Module()
    a4_layer.activation = "silu"
    a4_layer.w13_wire = torch.empty(0, dtype=torch.uint8)
    a4_layer.w2_wire = torch.empty(0, dtype=torch.uint8)
    a4_layer.w13_input_global_scale = torch.tensor([[1.25, 1.25]], dtype=torch.float32)
    a4_layer.w2_input_global_scale = torch.tensor([0.75], dtype=torch.float32)
    a4_method._intake = SimpleNamespace(release=lambda: None)
    a4_method._axes = {}
    a4_method._tiles = {}
    a4_method._w13_len = torch.full((1, 2), 8, dtype=torch.long)
    a4_method._w2_len = torch.full((1,), 8, dtype=torch.long)
    a4_method._input_global = {
        "w13": a4_layer.w13_input_global_scale,
        "w2": a4_layer.w2_input_global_scale,
    }
    a4_method._decode_device = lambda: cuda_dev
    a4_method.process_weights_after_loading(a4_layer)
    assert a4_layer.tessera_routed_fused is sentinel_a4
    assert len(seen_a4) == 1 and seen_a4[0][1]["gs13"] == 1.25 and seen_a4[0][1]["gs2"] == 0.75

    # Two-term W4A4 routed experts must fail closed on RDNA.
    a4_t2_method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(
        {"activation_contract": "e2m1_group16_ue4m3_dynamic_t2"}, "model.layers.0.mlp.experts", "resident", fake_layer,
    )
    a4_t2_method._intake = SimpleNamespace(release=lambda: None)
    a4_t2_method._axes = {}
    a4_t2_method._w13_len = torch.full((1, 2), 8, dtype=torch.long)
    a4_t2_method._w2_len = torch.full((1,), 8, dtype=torch.long)
    a4_t2_method._input_global = {}
    with pytest.raises(ValueError, match="two-term W4A4 routed experts are not supported on RDNA"):
        a4_t2_method.process_weights_after_loading(SimpleNamespace(activation="silu"))


# --------------------------------------------------------------------------
# Live gfx1201 / gfx1151 silicon end-to-end verification
# --------------------------------------------------------------------------

def test_live_rdna_dense_w4a16_w4a8_w4a4_match_reference():
    _live_rdna()
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.rdna_regdirect_launch import (
        RDNA_DENSE_A4_PAIR, RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR,
    )
    from tessera.serving import rdna_dispatch as rd

    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(303)
    rates = (3,) * 16 + (5,) * 16 + (4,) * 16 + (2,) * 16
    x_full = torch.randn((19, 64), generator=gen, dtype=torch.bfloat16).to(device).contiguous()

    # 1. W4A16 (TESSERA_BF16) multi-role fused module with nonzero row-cut initial_state
    u0 = _make_channel_unit(64, 64, family="value", rates=rates, row_offset=64, seed=51, device=device)
    u1 = _make_channel_unit(64, 64, family="value", rates=rates, row_offset=0, seed=52, device=device)
    mod_bf16 = rd.prepare_rdna_dense_module([("q", u0), ("k", u1)], family="value", device=device)
    assert mod_bf16.launch_pair == RDNA_DENSE_BF16_PAIR
    assert mod_bf16.packed_bytes() > 0
    s0 = rdna_regdirect_bf16.repack_bf16_unit(u0, device=device)
    s1 = rdna_regdirect_bf16.repack_bf16_unit(u1, device=device)
    for m in (0, 1, 5, 19):
        x = x_full[:m].contiguous()
        got = mod_bf16.apply(x)
        want = torch.cat([rdna_regdirect_bf16.dense(x, s0), rdna_regdirect_bf16.dense(x, s1)], dim=1)
        assert torch.isfinite(got).all()
        assert torch.equal(got, want)

    # 2. W4A8 (TESSERA_FP8) T1 and T2 multi-role fused modules via rdna_quant
    f0 = _make_channel_unit(64, 64, family="e4m3", rates=rates, row_offset=64, seed=61, device=device)
    f1 = _make_channel_unit(64, 64, family="e4m3", rates=rates, row_offset=0, seed=62, device=device)
    mod_fp8_t1 = rd.prepare_rdna_dense_module([("q", f0), ("k", f1)], family="e4m3", device=device, two_term=False)
    mod_fp8_t2 = rd.prepare_rdna_dense_module([("q", f0), ("k", f1)], family="e4m3", device=device, two_term=True)
    assert mod_fp8_t1.launch_pair == RDNA_DENSE_FP8_PAIR
    assert mod_fp8_t2.launch_pair == RDNA_DENSE_FP8_T2_PAIR
    e0 = rdna_regdirect.repack_e4m3_unit(f0, device=device)
    e1 = rdna_regdirect.repack_e4m3_unit(f1, device=device)
    for m in (0, 1, 5, 19):
        x = x_full[:m].contiguous()
        got_t1 = mod_fp8_t1.apply(x)
        got_t2 = mod_fp8_t2.apply(x)
        if m == 0:
            assert got_t1.shape == (0, 128) and got_t2.shape == (0, 128)
        else:
            xq, a_s = rdna_quant.fp8_per_token_dynamic(x)
            want_t1 = torch.cat([
                rdna_regdirect.forward(e0.wire, e0.tables, e0.scales, xq, a_s),
                rdna_regdirect.forward(e1.wire, e1.tables, e1.scales, xq, a_s),
            ], dim=1)
            assert torch.isfinite(got_t1).all()
            assert torch.equal(got_t1, want_t1)
            xh, sh, xl, sl = rdna_quant.e4m3_per_row_unfloored_t2(x)
            want_t2 = torch.cat([
                rdna_regdirect.forward(e0.wire, e0.tables, e0.scales, xh, sh, x_lo=xl, a_scale_lo=sl),
                rdna_regdirect.forward(e1.wire, e1.tables, e1.scales, xh, sh, x_lo=xl, a_scale_lo=sl),
            ], dim=1)
            assert torch.isfinite(got_t2).all()
            assert torch.equal(got_t2, want_t2)

    # 3. W4A4 and W4A16 (TESSERA_NVFP4) multi-role fused modules via rdna_regdirect_a4
    from tessera.rdna_regdirect_launch import RDNA_DENSE_A4_BF16_PAIR
    a0 = _make_lut_unit(64, 64, rates=rates, row_offset=64, global_scale=0.5, seed=71, device=device)
    a1 = _make_lut_unit(64, 64, rates=rates, row_offset=0, global_scale=0.75, seed=72, device=device)
    mod_a4 = rd.prepare_rdna_dense_module([("q", a0), ("k", a1)], family="e2m1", device=device, input_global=1.25)
    mod_a4_bf16 = rd.prepare_rdna_dense_module([("q", a0), ("k", a1)], family="e2m1", device=device, w4a16=True)
    assert mod_a4.launch_pair == RDNA_DENSE_A4_PAIR
    assert mod_a4_bf16.launch_pair == RDNA_DENSE_A4_BF16_PAIR
    w0 = rdna_regdirect_a4.repack_a4_unit(a0, device=device)
    w1 = rdna_regdirect_a4.repack_a4_unit(a1, device=device)
    for m in (0, 1, 5, 19):
        x = x_full[:m].contiguous()
        got_a4 = mod_a4.apply(x)
        got_a4_bf16 = mod_a4_bf16.apply(x)
        if m == 0:
            assert got_a4.shape == (0, 128) and got_a4_bf16.shape == (0, 128)
        else:
            ac, asc = rdna_quant.e2m1_group16_ue4m3_static(x, 1.25)
            want_a4 = torch.cat([
                rdna_regdirect_a4.dense(w0, ac, asc, input_global=1.25),
                rdna_regdirect_a4.dense(w1, ac, asc, input_global=1.25),
            ], dim=1)
            assert torch.isfinite(got_a4).all()
            assert torch.equal(got_a4, want_a4)
            want_a4_bf16 = torch.cat([
                rdna_regdirect_a4.dense_bf16(w0, x),
                rdna_regdirect_a4.dense_bf16(w1, x),
            ], dim=1)
            assert torch.isfinite(got_a4_bf16).all()
            assert torch.equal(got_a4_bf16, want_a4_bf16)


@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_packed_bundles_whose_units_serve_one_table_hold_it_once(monkeypatch, family):
    """The serving entry: bundle tables are views into ``table_all``/``codes_all``.  When every
    unit serves one table, the owner holds one [1, 1, 2^L] bank that w2 reads, priced so."""
    from tessera.resident_pricing import rdna_regdirect_stack_bytes
    from tessera.serving import rdna_dispatch as rd, rdna_target

    _stub_rdna_device(monkeypatch, "gfx1201")
    monkeypatch.setattr(rd, "_warm_rdna_extensions", lambda *args, **kwargs: None)
    monkeypatch.setattr(rd, "require_rdna_device", lambda device, context: "gfx1201")
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, context: "gfx1201")
    bundles, *_ = _make_packed_moe_bundles(family, one_table=True)
    owner = rd.prepare_rdna_moe_from_packed(bundles, **({"gs13": 1.25, "gs2": 0.75} if family == "e2m1" else {}))
    assert tuple(owner.w13.tables.shape) == (1, 1, 1 << 12) and owner.w2.tables is owner.w13.tables
    published = {"value": "TESSERA_BF16", "e4m3": "TESSERA_FP8", "e2m1": "TESSERA_NVFP4"}[family]
    assert owner.resident_bytes() == sum(
        rdna_regdirect_stack_bytes(published, 64, [(4,) * 64] * 3, projection_group=group, window_bits=12,
                                   experts=3, table_experts=experts, tables_per_expert=1)
        for group, experts in (("gate_up", 1), ("down", 0)))


def test_live_rdna_routed_moe_all_families_match_reference():
    _live_rdna()
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.rdna_regdirect_launch import (
        RDNA_ROUTED_A4_BF16_PAIR, RDNA_ROUTED_A4_PAIR, RDNA_ROUTED_BF16_PAIR, RDNA_ROUTED_FP8_PAIR,
        RDNA_ROUTED_FP8_T2_PAIR,
    )
    from tessera.serving import rdna_dispatch as rd

    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(404)
    experts = 3
    rates_gu = [(3,) * 16 + (5,) * 16 + (4,) * 16 + (2,) * 16 for _ in range(experts)]
    rates_dn = [(4,) * 16 + (3,) * 16 + (5,) * 16 + (2,) * 16 for _ in range(experts)]
    x_full = torch.randn((8, 64), generator=gen, dtype=torch.bfloat16).to(device).contiguous()
    shared_full = torch.randn((8, 64), generator=gen, dtype=torch.bfloat16).to(device).contiguous()
    ids_k2 = torch.tensor([[0, 2], [1, 0], [2, 1], [0, 1], [2, 0], [1, 2], [0, 2], [1, 0]],
                          dtype=torch.int32, device=device)
    rw_k2 = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2],
                          [0.25, 0.75], [0.9, 0.1], [0.3, 0.7], [0.55, 0.45]],
                         dtype=torch.float32, device=device)
    ids_k1 = ids_k2[:, :1].contiguous()
    rw_k1 = rw_k2[:, :1].contiguous()
    limit = 2.5

    for family, two_term, expected_pair, gs_kw in (
        ("value", False, RDNA_ROUTED_BF16_PAIR, {}),
        ("e4m3", False, RDNA_ROUTED_FP8_PAIR, {}),
        ("e4m3", True, RDNA_ROUTED_FP8_T2_PAIR, {}),
        ("e2m1", False, RDNA_ROUTED_A4_PAIR, {"gs13": 1.25, "gs2": 0.75}),
        ("e2m1", False, RDNA_ROUTED_A4_BF16_PAIR, {"w4a16": True}),
    ):
        bundles, _, _, _ = _make_packed_moe_bundles(
            family, experts=experts, hidden=64, inter=64,
            rates_gu=rates_gu, rates_dn=rates_dn, row_offset=64, device=device,
        )
        owner = rd.prepare_rdna_moe_from_packed(bundles, two_term=two_term, **gs_kw)
        assert owner.launch_pair == expected_pair
        assert owner.resident_bytes() > 0

        # Empty batch returns [0, hidden] cleanly without launching.
        assert owner(x_full[:0], ids_k2[:0], rw_k2[:0], swiglu_limit=limit).shape == (0, 64)

        for on_input, ids, rw in ((False, ids_k2, rw_k2), (True, ids_k1, rw_k1)):
            for m in (1, 8):
                x = x_full[:m].contiguous()
                sh = shared_full[:m].contiguous()
                got = owner(x, ids[:m], rw[:m], shared=sh,
                            apply_router_weight_on_input=on_input, swiglu_limit=limit)
                x_in = (x * rw[:m].reshape(-1, 1).to(x.dtype)).contiguous() if on_input else x
                if family == "value":
                    rt = rdna_regdirect_bf16.route(ids[:m], rw[:m], experts)
                    h = rdna_regdirect_bf16.routed_gate_up(x_in, owner.w13, rt, limit=limit)
                    r = rdna_regdirect_bf16.routed_down(h, owner.w2, rt, sorted_input=True,
                                                        mul_weight=not on_input)
                    want = rdna_regdirect_bf16.token_sum(r, ids.shape[1], shared=sh)
                elif family == "e4m3" and not two_term:
                    rt = rdna_regdirect.route(ids[:m], rw[:m], experts)
                    xq, a1 = rdna_quant.fp8_per_token_dynamic(x_in)
                    h = rdna_regdirect.forward(owner.w13.wire, owner.w13.tables, owner.w13.scales,
                                               xq, a1, routing=rt, a_row_mode=0, mul_weight=False, limit=limit)
                    hq, a2 = rdna_quant.fp8_per_token_dynamic(h)
                    r = rdna_regdirect.forward(owner.w2.wire, owner.w2.tables, owner.w2.scales,
                                               hq, a2, routing=rt, a_row_mode=1, mul_weight=not on_input)
                    want = rdna_regdirect.token_sum(r, ids.shape[1], shared=sh)
                elif family == "e4m3":
                    rt = rdna_regdirect.route(ids[:m], rw[:m], experts)
                    xh, s1h, xl, s1l = rdna_quant.e4m3_per_row_unfloored_t2(x_in)
                    h = rdna_regdirect.forward(owner.w13.wire, owner.w13.tables, owner.w13.scales,
                                               xh, s1h, x_lo=xl, a_scale_lo=s1l,
                                               routing=rt, a_row_mode=0, mul_weight=False, limit=limit)
                    hh, s2h, hl, s2l = rdna_quant.e4m3_per_row_unfloored_t2(h)
                    r = rdna_regdirect.forward(owner.w2.wire, owner.w2.tables, owner.w2.scales,
                                               hh, s2h, x_lo=hl, a_scale_lo=s2l,
                                               routing=rt, a_row_mode=1, mul_weight=not on_input)
                    want = rdna_regdirect.token_sum(r, ids.shape[1], shared=sh)
                elif gs_kw.get("w4a16"):
                    rw_eff = torch.ones_like(rw[:m]) if on_input else rw[:m]
                    rt = rdna_regdirect_a4.route(ids[:m], rw_eff, experts)
                    h = rdna_regdirect_a4.routed_gate_up_bf16(owner.w13, x_in, rt, limit=limit)
                    want = rdna_regdirect_a4.routed_down_sum_bf16(owner.w2, h, rt, shared=sh)
                else:
                    rw_eff = torch.ones_like(rw[:m]) if on_input else rw[:m]
                    rt = rdna_regdirect_a4.route(ids[:m], rw_eff, experts)
                    ac, asc = rdna_quant.e2m1_group16_ue4m3_static(x_in, 1.25)
                    hc, hsc = rdna_regdirect_a4.routed_gate_up_quant(
                        owner.w13, ac, asc, rt, input_global=1.25, output_global=0.75, limit=limit)
                    want = rdna_regdirect_a4.routed_down_sum(
                        owner.w2, hc, hsc, rt, input_global=0.75, shared=sh)
                assert torch.isfinite(got).all(), (family, two_term, on_input, m)
                assert torch.equal(got, want), (family, two_term, on_input, m)


_ROUTER_MODULES = {
    "GroupedTopKRouter": "grouped_topk_router",
    "FusedTopKRouter": "fused_topk_router",
    "FusedTopKBiasRouter": "fused_topk_bias_router",
}


def _routing_context(monkeypatch):
    import sys

    _install_fake_vllm(monkeypatch)
    envs = SimpleNamespace(VLLM_MOE_SKIP_PADDING=False)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(
        is_forward_context_available=lambda: False, get_forward_context=lambda: None))
    for name, module in _ROUTER_MODULES.items():
        path = "vllm.model_executor.layers.fused_moe.router." + module
        monkeypatch.setitem(sys.modules, path, SimpleNamespace(**{name: type(name, (SimpleNamespace,), {})}))
    config = SimpleNamespace(model_config=SimpleNamespace(enable_return_routed_experts=False),
                             compilation_config=SimpleNamespace(static_forward_context={}))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(get_current_vllm_config_or_none=lambda: config))
    return config


def _router(layer, name="GroupedTopKRouter"):
    fields = dict(top_k=layer.top_k, scoring_func=layer.scoring_func, renormalize=layer.renormalize)
    if name != "FusedTopKRouter":
        fields.update(routed_scaling_factor=layer.routed_scaling_factor,
                      e_score_correction_bias=layer.e_score_correction_bias)
    if name == "GroupedTopKRouter":
        fields.update(num_expert_group=layer.num_expert_group, topk_group=layer.topk_group)
    import sys
    module = sys.modules["vllm.model_executor.layers.fused_moe.router." + _ROUTER_MODULES[name]]
    return getattr(module, name)(**fields)


@pytest.mark.parametrize("case", [
    "ZeroExpertRouter", "_hash_indices_table", "hash_indices_table", "bias_vl", "image_sentinel_lo", "_routing_replay_out", "capture_fn",
    "num_fused_shared_experts", "eplb_state", "missing_runner", "wrong_layer", "missing_router", "single_expert",
    "scoring_func", "renormalize", "routed_scaling_factor", "e_score_correction_bias", "top_k",
    "num_expert_group", "topk_group", "same_name", "subclass",
])
def test_monolithic_requires_matching_runner_policy(monkeypatch, case):
    from tessera.serving import moe_route

    config = _routing_context(monkeypatch)
    method = moe_route.RdnaRoutingMethod()
    method._routing_config = moe_route.routing_model_config()
    method.moe = SimpleNamespace(moe_parallel_config=SimpleNamespace(), experts_per_token=1)
    layer = torch.nn.Module()
    layer.layer_name = "model.layers.2.feed_forward.experts"
    layer.use_grouped_topk, layer.num_expert_group, layer.topk_group = True, 1, 1
    layer.scoring_func, layer.renormalize, layer.top_k = "sigmoid", True, 1
    layer.routed_scaling_factor, layer.e_score_correction_bias = 2.5, None
    owner = moe_route.ResidentRdnaMoE()
    owner.device, owner.experts = torch.device("cpu"), 32
    method._bind_routing(layer, owner)
    router = _router(layer, "FusedTopKBiasRouter" if case.endswith("hash_indices_table") else "GroupedTopKRouter")
    context = config.compilation_config.static_forward_context
    runner = context[layer.layer_name] = SimpleNamespace(routed_experts=layer, router=router)
    assert method.is_monolithic
    if case == "missing_runner":
        context.clear()
    elif case == "wrong_layer":
        runner.routed_experts = torch.nn.Module()
    elif case == "missing_router":
        runner.router = None
    elif case in ("ZeroExpertRouter", "same_name", "subclass"):
        base = type(router) if case == "subclass" else SimpleNamespace
        name = case if case == "ZeroExpertRouter" else type(router).__name__
        runner.router = type(name, (base,), {})(**vars(router))
    elif case == "single_expert":
        owner.experts = 1
    else:
        changes = dict(scoring_func="softmax", renormalize=False, routed_scaling_factor=1., top_k=2,
                       e_score_correction_bias=torch.zeros(32), num_expert_group=2, topk_group=2,
                       image_sentinel_lo=7, num_fused_shared_experts=1)
        setattr(router, case, changes.get(case, object()))
    assert not method.is_monolithic, case


@pytest.mark.parametrize("family", ["value", "e2m1"])
def test_prepare_unindexed_cuda_uses_current_device(monkeypatch, family):
    from tessera import rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.serving import rdna_dispatch as rd

    a4 = family == "e2m1"
    unit = _make_lut_unit() if a4 else _make_channel_unit()
    _stub_rdna_device(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(rd, "_warm_rdna_extensions", lambda *a, **kw: None)
    module, stem = (rdna_regdirect_a4, "a4") if a4 else (rdna_regdirect_bf16, "bf16")
    for kind in ("unit", "stack"):
        monkeypatch.setattr(module, f"repack_{stem}_{kind}", lambda *a, **kw: SimpleNamespace(tables=None))
    if a4:
        monkeypatch.setattr(module, "_wire", lambda frag: None)
    moe = rd.prepare_rdna_moe_from_units([unit], [unit], [unit], family=family, device="cuda",
                                         **(dict(gs13=1., gs2=1.) if a4 else {}))
    dense = rd.prepare_rdna_dense_module([("q", unit)], family=family, device="cuda",
                                         **(dict(input_global=1.) if a4 else {}))
    assert (moe.device, dense.device) == (torch.device("cuda:3"),) * 2


@pytest.mark.parametrize("family,two_term", [("value", False), ("e4m3", False), ("e4m3", True), ("e2m1", False)])
@pytest.mark.parametrize("fake", [False, True])
def test_published_rdna_op_accepts_one_routing_input(family, two_term, fake):
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import FakeTensorMode
    from tessera.serving import rdna_dispatch as rd

    symbol, _ = rd.rdna_launch_pair(family, structure="routed_moe", two_term=two_term)
    namespace, name = symbol.split("::")
    ops = getattr(torch.ops, namespace)
    assert not hasattr(ops, name + "_monolithic")
    op = getattr(ops, name)
    with FakeTensorMode() if fake else nullcontext():
        x = torch.empty(0, 64, dtype=torch.bfloat16)
        ids, weights, logits = torch.empty(0, 1, dtype=torch.int32), torch.empty(0, 1), torch.empty(0, 2)
        planes = [torch.empty(2)] * 2
        extra = (1., 1.) if family == "e2m1" else ()
        if family in ("value", "e4m3"):
            from tessera.errors import GrammarError

            planes[1] = torch.empty(2, 1, 1, 4, 1, 16, dtype=torch.int16)
            bad = [planes[0], torch.empty(2, 1, 2, 4, 2, 16, dtype=torch.int16)]
            with pytest.raises(GrammarError, match="seeds"):
                op(x, ids, weights, None, bad, planes, 64, 64, 12, 12, False, float("inf"))
        args = (None, planes, planes, 64, 64, 12, 12, *extra, False, float("inf"))
        assert op(x, ids, weights, *args).shape == op(x, None, None, *args, router_logits=logits, top_k=1).shape == x.shape
        for bad_ids, bad_weights, raw in ((ids, weights, logits), (None, None, None), (ids, None, None), (None, weights, None)):
            with pytest.raises(ValueError, match="expert_ids.*routing_weights"):
                op(x, bad_ids, bad_weights, *args, router_logits=raw)
        for bad_kw in (
            dict(expert_inverse=torch.arange(2, dtype=torch.int32)),
            dict(bias=torch.zeros(2)),
            dict(top_k=1),
            dict(scoring_func="softmax"),
            dict(renormalize=False),
            dict(routed_scaling_factor=2.0),
        ):
            with pytest.raises(ValueError, match="require router_logits"):
                op(x, ids, weights, *args, **bad_kw)
        allowed = (torch.bfloat16,) if family == "value" else (
            (torch.bfloat16, torch.float16, torch.float32) if two_term else (torch.bfloat16, torch.float16))
        rejected = [dt for dt in (torch.float16, torch.float32, torch.float64) if dt not in allowed]
        for dt in allowed:
            assert op(torch.empty(0, 64, dtype=dt), ids, weights, *args).shape == x.shape
        for bad_x, bad_ids, bad_w, match in (
            (x, torch.empty(1, 1, dtype=torch.int32), torch.empty(1, 1), "expert_ids.*routing_weights"),
            (x, ids, torch.empty(0, 2), "expert_ids.*routing_weights"),
            (x, torch.empty(0, 0, dtype=torch.int32), torch.empty(0, 0), "expert_ids.*routing_weights"),
            (x, torch.empty(0, 1, dtype=torch.float32), weights, "dtype|int32"),
            (x, ids, torch.empty(0, 1, dtype=torch.int32), "floating"),
            (x, torch.empty(0, 1, dtype=torch.int32, device="meta"), weights, "device"),
            *((torch.empty(0, 64, dtype=dt), ids, weights, "RDNA MoE input") for dt in rejected),
            (torch.empty(0, 63, dtype=torch.bfloat16), ids, weights, "64"),
        ):
            with pytest.raises(ValueError, match=match):
                op(bad_x, bad_ids, bad_w, *args)


def _check_monolithic_policy(monkeypatch, layer, model, owner, method, router):
    moe = layer.moe_config
    parallel = moe.moe_parallel_config
    with monkeypatch.context() as m:
        m.setattr(layer, "scoring_func", "softmax")
        m.setitem(layer._parameters, "e_score_correction_bias", None)
        m.setattr(router, "e_score_correction_bias", None)
        m.setattr(router, "scoring_func", "softmax")
        m.setattr(moe, "routing_method", SimpleNamespace(name="RenormalizeNaive"))
        assert method.is_monolithic
        m.setattr(owner, "experts", 16383)
        m.setattr(layer, "top_k", 16)
        m.setattr(router, "top_k", 16)
        m.setattr(moe, "experts_per_token", 16)
        assert method.is_monolithic
        m.setattr(owner, "experts", 16384)
        assert not method.is_monolithic
        m.setattr(owner, "experts", 16383)
        m.setattr(layer, "top_k", 17)
        m.setattr(router, "top_k", 17)
        m.setattr(moe, "experts_per_token", 17)
        assert not method.is_monolithic
    for obj, name, bad in (
        (layer, "expert_map", torch.arange(3)), (layer, "use_ep", True), (parallel, "use_ep", True),
        (parallel, "enable_eplb", True), (moe, "is_lora_enabled", True),
        (model, "enable_return_routed_experts", True), (model, "enable_return_routed_experts", None),
        (layer, "custom_routing_function", lambda: None), (layer, "apply_router_weight_on_input", True),
        (layer, "num_expert_group", 8), (layer, "topk_group", 2), (layer, "top_k", 17),
        (layer, "top_k", True), (moe, "experts_per_token", 1), (layer, "scoring_func", "sqrtsoftplus"),
        (moe, "routing_method", SimpleNamespace(name="Llama4")), (moe, "routing_method", SimpleNamespace(name="Simulated")),
        (layer, "e_score_correction_bias", torch.nn.Parameter(torch.zeros(2))),
        (layer, "e_score_correction_bias", torch.nn.Parameter(torch.zeros(3).half())),
        (layer, "renormalize", 1), (layer, "routed_scaling_factor", float("inf")),
    ):
        with monkeypatch.context() as m:
            if name == "e_score_correction_bias":
                m.setitem(layer._parameters, name, bad)
            else:
                m.setattr(obj, name, bad, raising=False)
            assert not method.is_monolithic, name
            with pytest.raises(ValueError, match="external top-k"):
                method.apply_monolithic(layer, None, None)


@pytest.fixture(params=[
    ("value", False, [0, 1, 2]), ("e4m3", False, [2, 0, 1]),
    ("e4m3", True, [1, 2, 0]), ("e2m1", False, [0, 1, 2]),
])
def routing_method(request, monkeypatch):
    family, two_term, permutation = request.param
    from tessera.metadata import FP8_T2
    from tessera.serving import backend, moe_route, nvfp4_moe_route, rdna_target, rdna_dispatch
    from tessera.serving.scheme import ROUTES

    config = _routing_context(monkeypatch)
    monkeypatch.setattr(backend, "require_platform_backs", lambda *args: None)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *args: "gfx1201")
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda dev: True)
    monkeypatch.setattr(rdna_dispatch, "require_rdna_device", lambda *args: "gfx1201")
    monkeypatch.setattr(rdna_dispatch, "_warm_rdna_extensions", lambda *args, **kwargs: None)
    a4 = family == "e2m1"
    route = nvfp4_moe_route if a4 else moe_route
    kind = {"value": "TESSERA_BF16", "e4m3": "TESSERA_FP8", "e2m1": "TESSERA_NVFP4"}[family]
    contract = FP8_T2 if two_term else ROUTES[kind]["activation_contract"]
    bundles, *_ = _make_packed_moe_bundles(family)
    groups = {"w13": {"wire_stride": 8}, "w2": {"wire_stride": 8}}
    declared = dict(experts=3, expert_ids=permutation, family=kind, groups=groups, hidden_size=64,
                    intermediate_size=64, activation_contract=contract, expert_classes=bundles.expert_classes)
    monkeypatch.setattr(route, "validate_tessera_moe_scheme", lambda *a: declared)
    layer = torch.nn.Module()
    parallel = SimpleNamespace(tp_size=1, tp_rank=0, ep_size=1)
    moe = layer.moe_config = SimpleNamespace(is_act_and_mul=True, experts_per_token=2, moe_parallel_config=parallel,
                                           dp_size=1, pcp_size=1, is_sequence_parallel=False)
    layer.top_k, layer.renormalize, layer.scoring_func = 2, True, "sigmoid"
    layer.use_grouped_topk, layer.num_expert_group, layer.topk_group = True, 1, 1
    moe.routing_method = SimpleNamespace(name="DeepSeekV3")
    layer.routed_scaling_factor = 1.0
    layer.e_score_correction_bias = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
    layer.activation, layer.expert_map = "silu", None
    layer.tessera_mode, layer.tessera_activation_contract = "resident", contract
    layer.tessera_rows, layer.tessera_columns = 128, 64
    layer.w13_wire = layer.w2_wire = torch.empty(0)
    owner = rdna_dispatch.prepare_rdna_moe_from_packed(
        bundles, two_term=two_term, **(dict(gs13=1., gs2=1.) if a4 else {}))
    if a4:
        from tessera.serving import rdna_a4_dispatch
        method = route.build_tessera_nvfp4_moe_method(declared, "m.experts", "resident", layer)
        monkeypatch.setattr(route, "validate_moe_wire_lengths", lambda *a, **kw: None)
        monkeypatch.setattr(route, "_window_bundles", lambda *a: bundles)
        monkeypatch.setattr(rdna_a4_dispatch, "prepare_rdna_a4_moe_from_packed", lambda *a, **kw: owner)
        monkeypatch.setattr(route, "_static_input_global", lambda *a: 1.)
        layer.w13_input_global_scale = layer.w2_input_global_scale = torch.ones(1)
        method._input_global = {"w13": layer.w13_input_global_scale, "w2": layer.w2_input_global_scale}
        method._intake, method._axes = SimpleNamespace(release=lambda: None), {}
        method._decode_device = lambda: torch.device("cpu")
    else:
        from tessera.serving import rdna_window_dispatch
        monkeypatch.setattr(route, "_require_regdirect_stack", lambda *a: None)
        monkeypatch.setattr(route, "require_activation_execution", lambda *a: None)
        monkeypatch.setattr(rdna_window_dispatch, "prepare_rdna_window_moe_from_packed", lambda *a, **kw: owner)
        method = route.build_tessera_moe_method(declared, "m.experts", "resident", layer)
        method._rank_local_intake = SimpleNamespace(finish=lambda *a: bundles)
        method._research_phase = "loading"
    method._w13_len = method._w2_len = None
    layer.layer_name = "m.experts"
    runner = SimpleNamespace(routed_experts=layer, router=_router(layer))
    config.compilation_config.static_forward_context[layer.layer_name] = runner
    assert not method.is_monolithic
    method.process_weights_after_loading(layer)
    assert method.is_monolithic
    return SimpleNamespace(family=family, permutation=permutation, route=route, layer=layer, owner=owner,
                           method=method, config=config, runner=runner)


def test_monolithic_method_routes_live_logits(monkeypatch, routing_method):
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.routed_class_dispatch import _rdna_topk_route_planes

    case = routing_method
    family, permutation, route = case.family, case.permutation, case.route
    layer, owner, method, runner = case.layer, case.owner, case.method, case.runner
    a4 = family == "e2m1"
    moe = layer.moe_config
    _check_monolithic_policy(monkeypatch, layer, case.config.model_config, owner, method, runner.router)
    assert layer._parameters["e_score_correction_bias"] is runner.router.e_score_correction_bias

    layer.e_score_correction_bias.copy_(torch.tensor([.7, -.8, .25]))
    x = torch.arange(3 * 64).reshape(3, 64).bfloat16()
    logits = torch.tensor([[-1., 3., 0.], [3., 2., -1.], [-2., 2., 1.]])
    symbol, decoder = owner.launch_pair
    events = []
    monkeypatch.setattr(route, "emit_route", lambda _, **event: events.append(event))
    module = {"value": rdna_regdirect_bf16, "e4m3": rdna_regdirect, "e2m1": rdna_regdirect_a4}[family]
    topk = module.topk_route
    calls = []

    def observe(rows, **kw):
        calls.append(kw)
        assert torch.equal(rows, logits)
        return topk(rows, **kw)

    monkeypatch.setattr(module, "topk_route", observe)
    # CPU projections encode the storage expert and route weight in every output row.
    def down(rt):
        ids = torch.repeat_interleave(torch.arange(3) + 1, rt.offsets.diff().long())
        rows = torch.empty(rt.routes)
        rows[rt.flat_sorted.long()] = ids * rt.rw_sorted
        return rows[:, None].expand(-1, 64).bfloat16()

    def reduce(rows, k, **kw):
        return rows.reshape(-1, k, 64).sum(1)

    if family == "value":
        monkeypatch.setattr(module, "routed_gate_up", lambda x, w, rt, **kw: x)
        monkeypatch.setattr(module, "routed_down", lambda x, w, rt, **kw: down(rt))
        monkeypatch.setattr(module, "token_sum", reduce)
    elif family == "e4m3":
        monkeypatch.setattr(rdna_quant, "fp8_per_token_dynamic", lambda x: (x, x))
        monkeypatch.setattr(rdna_quant, "e4m3_per_row_unfloored_t2", lambda x: (x,) * 4)
        monkeypatch.setattr(module, "forward", lambda w, t, s, x, a, **kw:
                            down(kw["routing"]) if kw["a_row_mode"] else x)
        monkeypatch.setattr(module, "token_sum", reduce)
    else:
        monkeypatch.setattr(rdna_quant, "e2m1_group16_ue4m3_static", lambda rows, gs: (rows, rows))
        monkeypatch.setattr(module, "routed_gate_up_quant", lambda w, a, s, rt, **kw: (a, s))
        monkeypatch.setattr(module, "routed_down_sum", lambda w, a, s, rt, **kw: reduce(down(rt), rt.top_k))

    planes = _rdna_topk_route_planes(logits, top_k=2, bias=layer.e_score_correction_bias)
    order = planes[1].long().argsort()
    ids = torch.repeat_interleave(torch.arange(3), planes[0].diff().long())[order].reshape(-1, 2)
    weights = planes[2][order].reshape(-1, 2)
    modular = method.apply(layer, x, weights, ids, None, None)
    if not a4:
        monkeypatch.setattr(route, "storage_expert_ids", lambda *a: pytest.fail("extra remap"))
    from torch.utils._python_dispatch import TorchDispatchMode

    invoked = []

    class RecordOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            invoked.append(func._schema.name)
            return func(*args, **(kwargs or {}))

    from vllm import envs
    with monkeypatch.context() as m, RecordOps():
        m.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
        assert method.is_monolithic
        actual = method.apply_monolithic(layer, x, logits, input_ids=torch.arange(len(x)))
    assert symbol in invoked
    assert torch.equal(actual, modular) and actual.dtype == torch.bfloat16
    assert len(events) == 2 and events[0] == events[1]
    assert (events[0]["symbol"], events[0]["decoder"], events[0]["state"]) == (symbol, decoder, "served")
    assert len(calls) == 1
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        out = owner.apply_monolithic(mode.from_tensor(x), mode.from_tensor(logits), top_k=2, scoring_func="softmax",
                                     renormalize=False, routed_scaling_factor=1., bias=None)
        assert out.shape == x.shape and out.dtype == torch.bfloat16
    inverse = calls[0].get("expert_inverse")
    if permutation == [0, 1, 2]:
        assert inverse is None
    else:
        assert inverse.tolist() == [permutation.index(i) for i in range(3)]
    events.clear()
    empty = method.apply_monolithic(layer, x[:0], logits[:0])
    assert empty.shape == (0, 64) and empty.dtype == torch.bfloat16
    assert events == []
    empty_mod = method.apply(layer, x[:0], weights[:0], ids[:0], None, None)
    assert empty_mod.shape == (0, 64) and empty_mod.dtype == torch.bfloat16
    assert events == []
    allowed = (torch.bfloat16,) if family == "value" else (
        (torch.bfloat16, torch.float16, torch.float32) if owner.two_term else (torch.bfloat16, torch.float16))
    for dt in allowed:
        assert owner(torch.empty(0, 64, dtype=dt), ids[:0], weights[:0]).shape == (0, 64)
    for bad_x, bad_ids, bad_w in (
        (x[:0], torch.empty(0, 1, dtype=torch.float32), torch.empty(0, 1)),
        (x[:0], ids[:0], torch.empty(0, 2, dtype=torch.int32)),
        (x[:0], torch.empty(0, 0, dtype=torch.int32), torch.empty(0, 0)),
        (x[:0], torch.empty(0, 1, dtype=torch.int32, device="meta"), torch.empty(0, 1)),
        (torch.empty(0, 64, dtype=torch.float64), ids[:0], weights[:0]),
    ):
        with pytest.raises(ValueError):
            owner(bad_x, bad_ids, bad_w)
    for bad in (logits[:0, :2], logits[:0].double(), logits[:0].flatten(), logits[:0].to("meta")):
        with pytest.raises(ValueError, match="router_logits"):
            method.apply_monolithic(layer, x[:0], bad)
    assert len(calls) == 1
    if family == "value":
        layer.e_score_correction_bias = None
        layer.scoring_func, layer.use_grouped_topk = "softmax", False
        moe.routing_method = SimpleNamespace(name="RenormalizeNaive")
        layer.routed_scaling_factor = 2.5
        runner.router = _router(layer, "FusedTopKRouter")
        # vLLM's plain FusedTopKRouter takes no scale argument.
        chosen, ids = logits.softmax(-1).topk(2)
        expected = method.apply(layer, x, chosen / chosen.sum(1, keepdim=True), ids, None, None)
        assert torch.equal(method.apply_monolithic(layer, x, logits), expected)


@pytest.mark.parametrize("name", ["FusedTopKRouter", "FusedTopKBiasRouter"])
def test_monolithic_fused_router_padding(monkeypatch, routing_method, name):
    from vllm import envs

    layer, method = routing_method.layer, routing_method.method
    layer.use_grouped_topk = False
    if name == "FusedTopKRouter":
        layer.e_score_correction_bias = None
    routing_method.runner.router = _router(layer, name)
    assert method.is_monolithic
    for setting in (True, 0, None):
        with monkeypatch.context() as m:
            if setting is None:
                m.delattr(envs, "VLLM_MOE_SKIP_PADDING")
            else:
                m.setattr(envs, "VLLM_MOE_SKIP_PADDING", setting)
            assert not method.is_monolithic
            with pytest.raises(ValueError, match="external top-k"):
                method.apply_monolithic(layer, None, None)


def test_published_inverse_is_checked(routing_method):
    from tessera.errors import GrammarError

    owner = routing_method.owner
    op = owner._op.default
    assert "trusted_inverse" not in {arg.name for arg in op._schema.arguments}
    logits = torch.zeros(1, owner.experts)
    inverse = torch.full((owner.experts,), 99, dtype=torch.int32)
    with pytest.raises(GrammarError, match="expert_inverse"):
        op(torch.zeros(1, owner.hidden, dtype=torch.bfloat16), None, None, None,
           *owner._projection_args(), *owner._input_globals, False, float("inf"),
           router_logits=logits, top_k=1, expert_inverse=inverse)


@pytest.mark.parametrize("boundary", ["owner", "eager", "fake"])
@pytest.mark.parametrize("field", ["top_k", "scoring_func", "bias", "expert_inverse", "routed_scaling_factor"])
def test_empty_monolithic_checks_metadata(routing_method, boundary, field):
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import FakeTensorMode
    from tessera.errors import GrammarError

    owner = routing_method.owner
    with FakeTensorMode(allow_non_fake_inputs=True) if boundary == "fake" else nullcontext():
        x = torch.empty(0, owner.hidden, dtype=torch.bfloat16)
        logits = torch.empty(0, owner.experts)
        options = dict(top_k=1)
        options[field] = dict(top_k=0, scoring_func="bogus", bias=torch.empty(22),
                              expert_inverse=torch.empty(22, dtype=torch.int32), routed_scaling_factor=float("inf"))[field]
        with pytest.raises(GrammarError, match=field):
            if boundary == "owner":
                owner.apply_monolithic(x, logits, **options)
            else:
                owner._op(x, None, None, None, *owner._projection_args(), *owner._input_globals, False, float("inf"),
                          router_logits=logits, **options)


_GATHER_RATES = tuple(rate for rate in (8, 1, 7, 3, 6, 4, 2, 5) for _ in range(16))


def _gather_case(family, rows=130, device="cpu", half=16):
    """Return the stack, the full BF16 reference vocabulary and the custom-op call."""
    from tessera import rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.alphabet import E2M1_VALUES
    from tessera.rdna_fragment_wire import decode_rdna_fragment
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch
    from tessera.wire import scales_from_lut

    if family == "e2m1":
        rates = _GATHER_RATES * (4 if half > 64 else 1)
        unit = _make_lut_unit(rows, len(rates), rates=rates, row_offset=64, global_scale=0.75, seed=81, half=half)
        stack = rdna_regdirect_a4.repack_a4_unit(unit, device="cpu")
        nibbles = rdna_regdirect_a4.decode_a4_fragment(stack)[0, 0].long()
        packed = unit.scale_plane.reshape(-1, rows // 2).long()[:, torch.arange(rows) // 2]
        index = torch.where(torch.arange(rows) % 2 == 0, packed >> 4, packed & 15).T
        scale = scales_from_lut(index, unit.scale_lut, unit.global_scale)
        want = torch.tensor(E2M1_VALUES)[nibbles] * scale.repeat_interleave(half, 1)
        stack = stack.to(device)
        return stack, want.bfloat16(), lambda ids: rdna_a4_dispatch._rdna_gather_e2m1(
            ids, *stack.planes(), rows, 12)
    unit = _make_channel_unit(rows, 128, family=family, rates=_GATHER_RATES, row_offset=64, seed=82)
    if family == "value":
        stack = rdna_regdirect_bf16.repack_bf16_unit(unit, device="cpu")
        values = rdna_regdirect_bf16.dump(stack)[0, 0].float()
        op = rdna_window_dispatch._rdna_gather_bf16
    else:
        stack = rdna_regdirect.repack_e4m3_unit(unit, device="cpu")
        values = decode_rdna_fragment(stack.wire, stack.tables)[0, 0].view(torch.float8_e4m3fn).float()
        op = rdna_window_dispatch._rdna_gather_e4m3
    want = (values * stack.scales[0, 0, :, None]).bfloat16()
    stack = type(stack)(stack.wire.to(device), stack.tables.to(device), stack.scales.to(device))
    return stack, want, lambda ids: op(ids, *stack.wire.planes(), stack.tables, stack.scales, rows, 12)


def _same_bits(got, want):
    return got.shape == want.shape and got.dtype == torch.bfloat16 and torch.equal(
        got.cpu().view(torch.int16), want.cpu().view(torch.int16))


def _check_gather_contract(gather, want, device):
    n = want.shape[0]
    ids = torch.tensor([[0, n - 1, 64], [63, 1, n - 1]], device=device)
    for dtype in (torch.int32, torch.int64):
        assert _same_bits(gather(ids.to(dtype)), want[ids.cpu()])
    assert _same_bits(gather(torch._neg_view(-ids)), want[ids.cpu()])
    assert _same_bits(gather(ids[:0]), want[:0].reshape(0, 3, want.shape[1]))
    # Out-of-range IDs zero their rows without reading weight planes on both CPU and GPU.
    oob = torch.tensor([n - 1, -1, n, 0, 1 << 40], dtype=torch.int64, device=device)
    expect = want[[n - 1, 0, 0, 0, 0]].clone()
    expect[1:3] = 0
    expect[4] = 0
    assert _same_bits(gather(oob), expect)
    oob_i32 = torch.tensor([-1, n, n - 1], dtype=torch.int32, device=device)
    expect_i32 = want[[0, 0, n - 1]].clone()
    expect_i32[:2] = 0
    assert _same_bits(gather(oob_i32), expect_i32)
    with pytest.raises(ValueError, match="int32 or int64"):
        gather(ids.float())


@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_rdna_gather_cpu_matches_full_reference_decode(family):
    stack, want, op = _gather_case(family)
    _check_gather_contract(op, want, "cpu")
    # All-invalid IDs zero the entire output without touching any weight tile.
    all_bad = torch.tensor([[-1, want.shape[0]], [1 << 40, -7]], dtype=torch.int64)
    assert _same_bits(op(all_bad), torch.zeros((2, 2, want.shape[1]), dtype=torch.bfloat16))
    if family == "e2m1":
        for half in (128, 256):
            _, want, op = _gather_case(family, half=half)
            _check_gather_contract(op, want, "cpu")


@pytest.mark.parametrize("family", ["value", "e4m3"])
def test_window_empty_batch_checks_each_role_seed_shape(family):
    from tessera.errors import GrammarError
    from tessera.serving import rdna_window_dispatch as rd

    stack, _, _ = _gather_case(family)
    x = torch.empty(0, 128, dtype=torch.bfloat16)
    planes = [[t, t] for t in (*stack.wire.planes(), stack.tables, stack.scales)]
    calls = [(rd._rdna_dense_bf16, (x,))] if family == "value" else [
        (rd._rdna_dense_e4m3, (x, None)), (rd._rdna_dense_e4m3_t2, (x,))]
    gather = rd._rdna_gather_bf16 if family == "value" else rd._rdna_gather_e4m3
    ids = torch.empty(0, dtype=torch.long)
    for s, w in ((1, 1), (3, 4), (1, 4), (3, 1), (1, 2)):
        planes[1][1] = torch.zeros(1, s, 1, 8, w, 16, dtype=torch.int16)
        args = (ids, *(pair[1] for pair in planes), 130, 12)
        if (s, w) in ((1, 1), (3, 4)):
            assert gather(*args).shape == (0, 128)
        else:
            with pytest.raises(ValueError, match="seeds"):
                gather(*args)
    for fn, args in calls:
        planes[1][1] = stack.wire.seeds
        assert fn(*args, *planes, [130, 130], [12, 12]).shape == (0, 260)
        planes[1][1] = torch.zeros(1, 1, 1, 8, 4, 16, dtype=torch.int16)
        with pytest.raises(GrammarError, match="seeds"):
            fn(*args, *planes, [130, 130], [12, 12])


def _gather_module(family, stacks, rows, *, device="cpu", two_term=False):
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    names = [f"role{i}" for i in range(len(stacks))]
    common = dict(role_rows=[rows] * len(stacks), window_bits=[12] * len(stacks), columns=128, device=device)
    if family == "e2m1":
        return rdna_a4_dispatch.PreparedRdnaA4DenseModule(names, stacks, input_global=1.0, **common)
    return rdna_window_dispatch.PreparedRdnaWindowDenseModule(
        names, stacks, family=family, two_term=two_term, **common)


@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_rdna_dense_module_gathers_from_the_planes_apply_reads(monkeypatch, family):
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    stack, want, _ = _gather_case(family)
    module = _gather_module(family, [stack], 130)
    before = module.packed_bytes()
    ids = torch.tensor([[129, 0, 64], [5, 5, 128]])
    assert _same_bits(module.gather(ids), want[ids])
    assert module.packed_bytes() == before
    if family == "e4m3":
        t2_module = _gather_module(family, [stack], 130, two_term=True)
        assert _same_bits(t2_module.gather(ids), want[ids])
    owner, name = ((rdna_a4_dispatch, "_rdna_gather_e2m1") if family == "e2m1" else
                   (rdna_window_dispatch, {"value": "_rdna_gather_bf16", "e4m3": "_rdna_gather_e4m3"}[family]))
    seen = []
    monkeypatch.setattr(owner, name, lambda ids, *planes: seen.extend(
        t.data_ptr() for t in planes if isinstance(t, torch.Tensor)))
    module.gather(ids)
    assert seen == [t.data_ptr() for _, t in module.named_tensors()]
    with pytest.raises(ValueError, match="one-role module"):
        _gather_module(family, [stack, stack], 130).gather(ids)


@pytest.mark.parametrize("family", ["value", "e4m3"])
def test_one_role_window_owner_checks_its_copied_index_planes_at_construction(monkeypatch, family):
    """#2593: a first apply() inside HIP graph capture must find the owned index copies checked."""
    from tessera.errors import GrammarError

    stack, _, _ = _gather_case(family)
    reads = []
    tolist = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: reads.append(t) or tolist(t))
    module = _gather_module(family, [stack], 130)
    assert len(reads) == 3, "construction must read each owned index copy once"
    # apply() rebuilds the wire from the owner's tensors in the custom op and checks it before the
    # extension load, which needs ROCm; the check must not read an owned plane on the host.
    x = torch.ones((2, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ROCm"):
        if family == "value":
            module.apply(x)
        else:
            module.apply(x.to(torch.float8_e4m3fn), torch.ones(2))
    assert len(reads) == 3, "apply() read an owned index plane on the host"
    stack.wire.kperm[0, 1] = stack.wire.kperm[0, 0]
    with pytest.raises(GrammarError, match="kperm"):
        _gather_module(family, [stack], 130)


@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_one_role_owner_gather_checks_no_index_plane_again(monkeypatch, family):
    """#3021: the owner checks its index planes at construction, and a gather does not check them again.

    The check reads each complete plane. The CPU reference decoder reads only views of them.
    """
    stack, want, _ = _gather_case(family)
    module = _gather_module(family, [stack], 130)
    index = [t for name, t in module.named_tensors() if name.rsplit(".", 1)[-1] in ("kperm", "rate_offsets", "expert_offsets")]
    assert len(index) == 3
    reads = []
    tolist = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: reads.append(t) or tolist(t))
    ids = torch.tensor([[129, 0, 64]])
    assert _same_bits(module.gather(ids), want[ids])
    assert not any(read is plane for read in reads for plane in index), "gather() read a complete index plane on the host"


@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_rdna_gather_empty_and_fake_reject_invalid_metadata_and_indices(family):
    import io
    from torch._subclasses.fake_tensor import FakeTensorMode
    from tessera.errors import GrammarError

    stack, want, _ = _gather_case(family)
    planes = list(stack.planes() if family == "e2m1" else (*stack.wire.planes(), stack.tables, stack.scales))
    target = {"value": "bf16", "e4m3": "e4m3", "e2m1": "e2m1"}[family]
    fn = getattr(torch.ops.tessera, f"rdna_regdirect_gather_{target}")
    empty_ids = torch.empty((0,), dtype=torch.int64)
    valid_ids = torch.tensor([0], dtype=torch.int64)

    # Empty eager calls must still reject bad metadata, undersized words, and malformed index planes.
    bad_words = list(planes)
    bad_words[0] = planes[0].float()
    with pytest.raises(ValueError):
        fn(empty_ids, *bad_words, 130, 12)
    short_words = list(planes)
    short_words[0] = torch.empty((0,), dtype=torch.int32)
    with pytest.raises(ValueError):
        fn(empty_ids, *short_words, 130, 12)
    with pytest.raises(ValueError):
        fn(empty_ids, *planes, 0, 12)
    with pytest.raises(ValueError):
        fn(empty_ids, *planes, 130, 9)
    if family == "e2m1":
        with pytest.raises(ValueError):
            fn(empty_ids, *planes, 129, 12)

    # check_rdna_indices refuses a duplicate kperm, a bad rate_offsets and an expert_offsets end outside
    # words by name, also for an empty batch.
    for idx, name, value in (
        (2, "kperm", torch.zeros_like(planes[2])),
        (3, "rate_offsets", planes[3] + 1),
        (4, "expert_offsets", torch.tensor([0, planes[0].numel() + 64], dtype=torch.int64)),
    ):
        bad = list(planes)
        bad[idx] = value
        for ids in (empty_ids, valid_ids):
            with pytest.raises(GrammarError, match=name):
                fn(ids, *bad, 130, 12)

    # A write to a checked plane moves its version, so the next call reads the plane again.
    written = [t.clone() for t in planes]
    assert _same_bits(fn(valid_ids, *written, 130, 12), want[valid_ids])
    written[4][1] = written[0].numel() + 64
    with pytest.raises(GrammarError, match="expert_offsets"):
        fn(valid_ids, *written, 130, 12)

    # Owners built and gathered under torch.inference_mode() must work and stay torch.save-pickleable,
    # and single-role A4 owners must pre-validate their final owned index planes so reconstructing
    # A4Fragment for the first apply() performs zero .tolist() host syncs while remaining pickleable.
    with torch.inference_mode():
        inf_stack, inf_want, _ = _gather_case(family)
        inf_owner = _gather_module(family, [inf_stack], 130)
        assert _same_bits(inf_owner.gather(valid_ids), inf_want[valid_ids])
    if family == "e2m1":
        from tessera import rdna_regdirect_a4 as a4
        from tessera.rdna_fragment_wire_a4 import A4Fragment

        owned_planes = [t for _, t in inf_owner.named_tensors()]
        rebuilt = A4Fragment(*owned_planes, inf_owner.rows, 12)
        orig_tolist = torch.Tensor.tolist
        tolist_calls = []

        def _counting_tolist(self):
            tolist_calls.append(tuple(self.shape))
            return orig_tolist(self)

        torch.Tensor.tolist = _counting_tolist
        try:
            assert a4._wire(rebuilt) == (1, 1, 8)
        finally:
            torch.Tensor.tolist = orig_tolist
        assert tolist_calls == [], f"rebuilt A4Fragment triggered host .tolist() syncs: {tolist_calls}"
    buf = io.BytesIO()
    torch.save(inf_owner, buf)
    buf.seek(0)
    reloaded = torch.load(buf, weights_only=False)
    assert _same_bits(reloaded.gather(valid_ids), inf_want[valid_ids])

    # Non-contiguous inference kperm must be rejected identically by eager and FakeTensorMode
    # (never silently contiguized by a dataclass inference clone before metadata validation).
    with torch.inference_mode():
        wide_kp = torch.empty((1, 2 * planes[2].shape[1]), dtype=torch.int32)
        wide_kp[:, ::2] = planes[2]
        noncontig_inf_kp = wide_kp[:, ::2]
        assert noncontig_inf_kp.is_inference() and not noncontig_inf_kp.is_contiguous()
        nc_planes = list(planes)
        nc_planes[2] = noncontig_inf_kp
        with pytest.raises(ValueError, match="contiguous"):
            fn(valid_ids, *nc_planes, 130, 12)
        with FakeTensorMode() as nc_mode:
            nc_fake = [nc_mode.from_tensor(t) for t in nc_planes]
            nc_f_ids = nc_mode.from_tensor(valid_ids)
            with pytest.raises(ValueError, match="contiguous"):
                fn(nc_f_ids, *nc_fake, 130, 12)

    # Owner isolates its private index planes from external mutations to the input stack.
    iso_stack, iso_want, _ = _gather_case(family)
    iso_owner = _gather_module(family, [iso_stack], 130)
    (iso_stack.expert_offsets if family == "e2m1" else iso_stack.wire.expert_offsets)[1] = 999999
    assert _same_bits(iso_owner.gather(valid_ids), iso_want[valid_ids])

    # FakeTensorMode must enforce the exact same metadata checks (including minimum words length) as eager.
    with FakeTensorMode() as mode:
        fake = [mode.from_tensor(t) for t in planes]
        f_ids = mode.from_tensor(torch.zeros((2, 3), dtype=torch.int64))
        with pytest.raises(ValueError):
            fn(f_ids, *fake, 0, 12)
        with pytest.raises(ValueError):
            fn(f_ids, *fake, 130, 9)
        bad_fake = list(fake)
        bad_fake[0] = fake[0].float()
        with pytest.raises(ValueError):
            fn(f_ids, *bad_fake, 130, 12)
        short_fake = list(fake)
        short_fake[0] = mode.from_tensor(torch.empty((0,), dtype=torch.int32))
        with pytest.raises(ValueError):
            fn(f_ids, *short_fake, 130, 12)
        if family == "e2m1":
            with pytest.raises(ValueError):
                fn(f_ids, *fake, 129, 12)


def test_rdna_gather_fake_kernels_and_export_preserve_shape_dtype_and_ops():
    from torch._subclasses.fake_tensor import FakeTensorMode

    for family in ("value", "e4m3", "e2m1"):
        stack, want, op = _gather_case(family)
        planes = stack.planes() if family == "e2m1" else (*stack.wire.planes(), stack.tables, stack.scales)
        with FakeTensorMode() as mode:
            fake = [mode.from_tensor(t) for t in planes]
            ids = mode.from_tensor(torch.zeros((2, 3), dtype=torch.int64))
            target = {"value": "bf16", "e4m3": "e4m3", "e2m1": "e2m1"}[family]
            fn = getattr(torch.ops.tessera, f"rdna_regdirect_gather_{target}")
            y = fn(ids, *fake, 130, 12)
            assert y.shape == (2, 3, 128) and y.dtype == torch.bfloat16
            with pytest.raises(ValueError, match="int32 or int64"):
                fn(ids.float(), *fake, 130, 12)

        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for i, t in enumerate(planes):
                    self.register_buffer(f"p{i}", t)

            def forward(self, ids):
                return fn(ids, *(getattr(self, f"p{i}") for i in range(len(planes))), 130, 12)

        ids = torch.tensor([[1, 129, 64]])
        exported = torch.export.export(Head(), (ids,))
        assert f"rdna_regdirect_gather_{target}" in str(exported.graph)
        assert _same_bits(exported.module()(ids), want[ids])


@pytest.mark.parametrize("rows", [130, 128000])
@pytest.mark.parametrize("family", ["value", "e4m3", "e2m1"])
def test_live_rdna_gather_matches_reference_in_eager_and_graph_replay(family, rows):
    _live_rdna()
    from tessera import rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.errors import GrammarError

    device = torch.device("cuda:0")
    if family == "e2m1" and rows == 130:
        for half in (128, 256):
            _, want, op = _gather_case(family, rows, device, half)
            _check_gather_contract(op, want, device)
    stack, want, op = _gather_case(family, rows, device)
    _check_gather_contract(op, want, device)
    module = _gather_module(family, [stack], rows, device=device)
    ids = torch.randint(0, rows, (4, 7), generator=torch.Generator().manual_seed(rows)).to(device)
    assert _same_bits(module.gather(ids), want[ids.cpu()])
    if family == "e4m3" and rows == 130:
        assert _same_bits(_gather_module(family, [stack], rows, device=device, two_term=True).gather(ids), want[ids.cpu()])
    if rows == 130:
        a4 = family == "e2m1"
        planes = list(stack.planes() if a4 else (*stack.wire.planes(), stack.tables, stack.scales))
        ext = (rdna_regdirect_a4 if a4 else rdna_regdirect_bf16 if family == "value" else rdna_regdirect)._extension(ids)
        flat = torch.tensor([0, rows - 1], device=device)

        def native(p, test_ids, test_out):
            if a4:
                return ext.gather(p, test_ids, test_out, rows, 12)
            return ext.gather(p[:6], p[6], test_ids, test_out, rows, 12)

        out = torch.empty((2, 128), device=device, dtype=torch.bfloat16)
        empty = torch.empty((0,), dtype=torch.int64, device=device), torch.empty((0, 128), dtype=torch.bfloat16, device=device)
        # The Python entry refuses malformed index planes by name before a launch, also for an empty batch.
        fn = getattr(torch.ops.tessera, "rdna_regdirect_gather_" + {"value": "bf16", "e4m3": "e4m3", "e2m1": "e2m1"}[family])
        for idx, name, value in (
            (2, "kperm", torch.zeros_like(planes[2])),
            (3, "rate_offsets", planes[3] + 1),
            (4, "expert_offsets", torch.tensor([0, planes[0].numel() + 64], device=device)),
        ):
            bad = list(planes)
            bad[idx] = value
            for test_ids in (flat, empty[0]):
                with pytest.raises(GrammarError, match=name):
                    fn(test_ids, *bad, rows, 12)
        # Inside a capture torch refuses the host read of planes that no call checked, so nothing launches.
        with pytest.raises(RuntimeError, match="graph capture"), torch.cuda.graph(torch.cuda.CUDAGraph()):
            fn(flat, *bad, rows, 12)
        # The native binding refuses misaligned seeds without a clone (a clone hides an overlap with out),
        # also for empty IDs, and refuses misaligned W4A4 words.
        shifts = [(1, ("8" if a4 else "16") + "-byte aligned seeds")] + [(0, "16-byte aligned words")] * a4
        for plane, reason in shifts:
            raw = torch.empty(planes[plane].numel() + 1, dtype=planes[plane].dtype, device=device)
            shifted = list(planes)
            shifted[plane] = raw[1:].view_as(planes[plane]).copy_(planes[plane])
            for test_ids, test_out in ((flat, out), empty):
                with pytest.raises(RuntimeError, match=reason):
                    native(shifted, test_ids, test_out)
    static = torch.zeros(9, dtype=torch.int64, device=device)
    module.gather(static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module.gather(static)
    gen = torch.Generator().manual_seed(7)
    for _ in range(3):
        fresh = torch.randint(0, rows, (9,), generator=gen)
        fresh[0] = -1
        fresh[1] = rows
        static.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        expect = want[fresh.clamp(0, rows - 1)].clone()
        expect[:2] = 0
        assert _same_bits(captured, expect)
    if rows == 130:
        # Inference-mode owner construction + gather + graph capture, alias resistance, and >64 live owners.
        with torch.inference_mode():
            inf_stack, inf_want, _ = _gather_case(family, rows, device)
            inf_mod = _gather_module(family, [inf_stack], rows, device=device)
            inf_ids = torch.tensor([0, -1, rows - 1, rows], dtype=torch.int64, device=device)
            inf_expect = inf_want[[0, 0, rows - 1, 0]].clone()
            inf_expect[1] = 0
            inf_expect[3] = 0
            assert _same_bits(inf_mod.gather(inf_ids), inf_expect)
            # Warm 65 additional live owners so FIFO eviction would evict inf_mod if a cap existed.
            extras = [_gather_module(family, [inf_stack], rows, device=device) for _ in range(65)]
            for extra in extras:
                extra.gather(inf_ids[:1])
            torch.cuda.synchronize()
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2):
                inf_captured = inf_mod.gather(inf_ids)
            g2.replay()
            torch.cuda.synchronize()
            assert _same_bits(inf_captured, inf_expect)
        # First nonempty apply() on a freshly prepared single-role owner directly inside
        # HIP graph capture (with NO prior eager apply()) must perform zero DtoH syncs (#2593).
        first_rates = (3,) * 32 + (5,) * 32 + (4,) * 32 + (2,) * 32
        if family == "e2m1":
            from tessera.serving.rdna_a4_dispatch import prepare_rdna_a4_dense

            unit = _make_lut_unit(rows, 128, rates=first_rates, seed=93)
            fresh = prepare_rdna_a4_dense([("vocab", unit)], device=device, input_global=1.0)
        else:
            from tessera.serving.rdna_window_dispatch import prepare_rdna_window_dense

            unit = _make_channel_unit(rows, 128, family=family, rates=first_rates, seed=93)
            fresh = prepare_rdna_window_dense([("vocab", unit)], family=family, device=device)
        x_cap = (torch.randn((4, 128), device=device, dtype=torch.bfloat16),)
        if family == "e4m3":  # a quantized activation, so capture loads no quantizer extension
            x_cap = (x_cap[0].to(torch.float8_e4m3fn), torch.ones((4,), device=device, dtype=torch.float32))
        torch.cuda.synchronize()
        g_first_apply = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_first_apply):
            cap_apply_out = fresh.apply(*x_cap)
            cap_rows = fresh.gather(flat)  # the first gather of this owner: it reads no index on the host
        g_first_apply.replay()
        torch.cuda.synchronize()
        eager_apply_out = fresh.apply(*x_cap)
        assert _same_bits(cap_apply_out, eager_apply_out)
        assert _same_bits(cap_rows, fresh.gather(flat))
        # Index planes that change after a capture. The kernel bounds each slot, so a replay reads and
        # writes nothing outside the planes, and a word span that the planes do not hold zeroes the rows.
        post = [t.clone() for t in planes]
        front = 16  # words before the plane, so a start that wraps to below the plane reads inside one buffer
        post[0] = torch.cat((post[0].new_zeros(front), post[0]))[front:]
        guard = torch.full((4, 128), 3.25, device=device, dtype=torch.bfloat16)
        post_out = guard[1:3]
        native(post, flat, post_out)
        torch.cuda.synchronize()
        g3 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g3):
            native(post, flat, post_out)

        def replay(plane, index, value):
            saved = post[plane].clone()
            post[plane][index] = value
            guard.fill_(3.25)
            g3.replay()
            torch.cuda.synchronize()
            post[plane].copy_(saved)
            assert _same_bits(guard[[0, 3]], torch.full_like(guard[[0, 3]], 3.25)), "store outside the output rows"
            return post_out.clone()

        zeros = torch.zeros_like(post_out)
        words = post[0].numel()
        assert _same_bits(replay(3, (0, -1), post[3][0, -1] - 1), zeros)  # a total rate below the word span
        assert _same_bits(replay(4, slice(None), torch.tensor([64, words + 64], device=device)), zeros)  # past words
        # A start past the end: eo1 - eo0 wraps to the word span, and words + eo0 wraps to `front` words below the plane.
        wrapped = torch.tensor([2**63 - front, words - front - 2**63], device=device)
        assert _same_bits(replay(4, slice(None), wrapped), zeros)
        for group in (8, -1):  # an original K group outside [0, groups)
            replay(2, (0, 1), group)
        replay(3, (0, 1), post[3][0, 0] + 9)  # a rate above 8, then a negative rate
        g3.replay()
        torch.cuda.synchronize()
        assert _same_bits(post_out, want[flat.cpu()])


def test_rdna_gather_isa_audit_rejects_all_scalar_8_and_16_bit_store_spellings():
    from _rdna_gather_isa import gather_failures

    def _asm(body_lines, *, name="_ZN7tessera4rdna18gather_rows_kernelILi12EEEvv"):
        return "\n".join([
            f"{name}:",
            *body_lines,
            f".amdhsa_kernel {name}",
            "  .amdhsa_private_segment_fixed_size 0",
            "  .amdhsa_group_segment_fixed_size 0",
            ".end_amdhsa_kernel",
            ".amdgpu_metadata",
            "  - .args: []",
            "    .name: " + name,
            "    .sgpr_spill_count: 0",
            "    .vgpr_spill_count: 0",
            "    .vgpr_count: 48",
            "    .wavefront_size: 32",
        ])

    vec16 = ["  global_store_b128 v[0:1], v[2:5], off", "  global_store_b128 v[0:1], v[6:9], off"]
    vec8 = ["  global_store_b64 v[0:1], v[2:3], off"]
    assert gather_failures(_asm(vec16), "gfx1201", (12,), 16) == []
    assert gather_failures(_asm(vec8), "gfx1201", (12,), 8) == []

    for bad_store in (
        "global_store_short v[0:1], v2, off",
        "global_store_short_d16_hi v[0:1], v2, off",
        "flat_store_short v[0:1], v2",
        "flat_store_short_d16_hi v[0:1], v2",
        "global_store_byte v[0:1], v2, off",
        "global_store_byte_d16_hi v[0:1], v2, off",
        "flat_store_byte v[0:1], v2",
        "flat_store_byte_d16_hi v[0:1], v2",
        "global_store_b16 v[0:1], v2, off",
        "global_store_d16_hi_b16 v[0:1], v2, off",
        "flat_store_b16 v[0:1], v2",
        "flat_store_d16_hi_b16 v[0:1], v2",
        "global_store_b8 v[0:1], v2, off",
        "global_store_d16_hi_b8 v[0:1], v2, off",
        "flat_store_b8 v[0:1], v2",
        "flat_store_d16_hi_b8 v[0:1], v2",
    ):
        fails = gather_failures(_asm([*vec16, f"  {bad_store}"]), "gfx1201", (12,), 16)
        assert any("scalar 8/16-bit global store" in msg for msg in fails), (bad_store, fails)


def test_a4_bf16_dispatch_uses_input_weight_once(monkeypatch):
    from tessera import rdna_quant, rdna_regdirect_a4 as a4
    from tessera.serving import rdna_a4_dispatch as rd, rdna_target

    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *_: "gfx1201")
    monkeypatch.setattr(rdna_quant, "_extension", lambda *_: pytest.fail("quantizer warmup"))
    monkeypatch.setattr(rdna_quant, "e2m1_group16_ue4m3_static", lambda *_: pytest.fail("quantizer"))
    monkeypatch.setattr(a4, "_extension", lambda *_: None)
    unit = _make_lut_unit()
    dense = rd.prepare_rdna_a4_dense([("q", unit)], device="cpu", w4a16=True)
    moe = rd.prepare_rdna_a4_moe_from_units([unit], [unit], [unit], device="cpu", w4a16=True)
    assert dense.symbol == "tessera::rdna_regdirect_dense_e2m1_bf16"
    assert moe.launch_pair[0] == "tessera::rdna_regdirect_routed_e2m1_bf16"
    x = torch.arange(128, dtype=torch.bfloat16).reshape(2, 64)
    ids, weights = torch.zeros(2, 1, dtype=torch.int32), torch.tensor([[0.5], [0.25]])
    monkeypatch.setattr(a4, "dense_bf16", lambda wire, x, out=None: x.clone())
    monkeypatch.setattr(a4, "route", lambda ids, weights, experts: weights)
    monkeypatch.setattr(a4, "routed_gate_up_bf16", lambda wire, x, rt, limit=None: x.square())
    monkeypatch.setattr(a4, "routed_down_sum_bf16", lambda wire, h, rt, shared=None: h * rt.bfloat16())
    assert torch.equal(dense.apply(x), x)
    assert torch.equal(moe(x, ids, weights), x.square() * weights.bfloat16())
    assert torch.equal(moe(x, ids, weights, apply_router_weight_on_input=True), (x * weights.bfloat16()).square())
    with pytest.raises(ValueError, match="bfloat16"):
        moe(x.half(), ids, weights)


@pytest.mark.parametrize("half", (16, 32, 64, 128, 256))
def test_a4_grouped_bundles_preserve_scale_width(monkeypatch, half):
    from tessera.serving import rdna_a4_dispatch as rd, rdna_target

    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *_: "gfx1201")
    bundles, *_ = _make_packed_moe_bundles("e2m1", hidden=256, inter=256, half=half)
    owner = rd.prepare_rdna_a4_moe_from_packed(bundles, w4a16=True, warm=lambda *_: None)
    assert owner.w13.half == owner.w2.half == half


def test_per_class_scale_rdna_refuses_mixed_widths_before_pack(monkeypatch):
    from tessera.serving import rdna_a4_dispatch as rd, rdna_target

    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *_: "gfx1201")
    bundles, *_ = _make_packed_moe_bundles("e2m1", hidden=256, inter=256, half=64)
    with pytest.raises(ValueError, match="scale_group_k"):
        rdna_target.units_from_grouped_bundle(replace(bundles.gate, expert_halves=(16, 64, 32)), "gate")
    gate, down = [_make_lut_unit(256, 256, half=k) for k in (256, 32)]
    good = [[gate, gate], [gate, gate], [down, down]]
    owner = rd.prepare_rdna_a4_moe_from_units(*good, device="cpu", w4a16=True, warm=lambda *_: None)
    assert (owner.w13.half, owner.w2.half) == (256, 32)
    for index in range(3):
        bad = good.copy()
        bad[index] = [bad[index][0], down if index < 2 else gate]
        with pytest.raises(ValueError, match="scale_group_k"):
            rd.prepare_rdna_a4_moe_from_units(*bad, device="cpu", w4a16=True, warm=lambda *_: None)


def _mx_unit(rows, cols, k, seed, device="cpu"):
    """A synthetic E4M3 window unit with an MX plane at width ``k`` (``None``: CHANNEL)."""
    unit = _make_channel_unit(rows, cols, family="e4m3", seed=seed, device=device)
    if k is None:
        return unit
    plane = torch.randint(110, 140, (rows, cols // k), generator=torch.Generator().manual_seed(seed), dtype=torch.uint8)
    return replace(unit, scale=torch.zeros(0, device=device), mx_scale=plane.to(device), scale_group_k=k)


def _mx_routed_price(gate, up, down, k, two_term):
    """The exporter's price of a routed MX stack of these units on gfx1201."""
    import hashlib

    from tessera.metadata import FP8_T2
    from tessera.rdna_regdirect import served_table
    from tessera.resident_pricing import rdna_routed_stack_resident_bytes
    from tessera.table_plan import rdna_routed_table_plan

    def layout(e, group, projection, unit):
        table = hashlib.sha256(served_table(unit).cpu().numpy().tobytes()).hexdigest()
        return dict(expert=e, group=group, projection=projection, rows=unit.rows, cols=unit.cols,
                    rates=tuple(unit.rep.rates), window_bits=unit.window_bits, table_sha256=table)

    layouts = [layout(e, group, projection, unit) for e in range(len(gate))
               for group, projection, unit in (("w13", "gate_proj", gate[e]), ("w13", "up_proj", up[e]),
                                               ("w2", "down_proj", down[e]))]
    units, _ = rdna_routed_stack_resident_bytes(
        "TESSERA_FP8", len(gate), layouts, backend="gfx1201", scale_group_k=k,
        activation_contract=FP8_T2 if two_term else "fp8_per_token_dynamic", table_plan=rdna_routed_table_plan)
    return units


def test_mx_units_pack_into_grouped_and_rdna_stacks_and_refuse_triton(monkeypatch):
    """E4M3 MX (#3147): the grouped builder keeps one MX plane per stack, RDNA reads it back per
    expert at one width, and the compact Triton GEMMs refuse it."""
    from tessera import window_gemm as wg
    from tessera.errors import GrammarError
    from tessera.serving import rdna_target as rt, rdna_window_dispatch as rw
    from tessera.serving.native_window import PreparedDenseNativeModule
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm

    gate, up, down = ([_mx_unit(256, 256, 128, seed + e) for e in range(2)] for seed in (10, 20, 30))
    dense = wg.prepare_window_gemm(gate[0], quantizer=None)
    assert dense.scale.numel() == 0 and dense.scale_group_k == 128 and torch.equal(dense.mx_scale, gate[0].mx_scale)
    x = torch.zeros(1, 256, dtype=torch.bfloat16)
    with pytest.raises(GrammarError, match="Triton dense GEMM cannot execute E4M3 MX"):
        dense(x)
    with pytest.raises(GrammarError, match="Triton dense GEMM cannot execute E4M3 MX"):
        PreparedDenseNativeModule([SimpleNamespace(name="w", rows=256, bundle=dense)], rows=256, columns=256,
                                  device=torch.device("cpu"), family="e4m3")

    stacks = [prepare_grouped_window_gemm(units, quantizer=None) for units in (gate, up, down)]
    uniform = stacks[0]
    assert uniform.scale_all.numel() == 0 and uniform.scale_group_k == 128 and uniform.expert_scale_group_ks is None
    assert torch.equal(uniform.mx_scale_all, torch.stack([u.mx_scale.reshape(-1) for u in gate]))
    with pytest.raises(GrammarError, match="grouped Triton GEMM cannot execute E4M3 MX"):
        uniform(x, torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1))
    widths = [gate[0], _mx_unit(256, 256, 256, 40)]
    mixed = prepare_grouped_window_gemm(widths, quantizer=None)
    assert mixed.scale_group_k == 128 and mixed.expert_scale_group_ks == (128, 256)
    assert torch.equal(mixed.mx_scale_all, torch.cat([u.mx_scale.reshape(-1) for u in widths]))
    with pytest.raises(GrammarError, match="mix CHANNEL and E4M3 MX"):
        prepare_grouped_window_gemm([gate[0], _mx_unit(256, 256, None, 41)], quantizer=None)

    # RDNA reads the grouped MX plane back per expert at one width, and refuses the widths it cannot read.
    for unit, back in zip(gate, rt.units_from_grouped_bundle(uniform, "ctx")):
        assert back.scale.numel() == 0 and back.scale_group_k == 128 and torch.equal(back.mx_scale, unit.mx_scale)
        assert rt.rdna_unit_refusal(back, family="e4m3") is None
    with pytest.raises(GrammarError, match="ctx: RDNA requires one MX scale_group_k per projection"):
        rt.units_from_grouped_bundle(mixed, "ctx")
    for k in (32, 64):
        assert "(128, 256)" in rt.rdna_unit_refusal(_mx_unit(256, 256, k, 42), family="e4m3")
    monkeypatch.setattr(rt, "require_rdna_device", lambda *a: "gfx1201")
    bundles = SimpleNamespace(gate=stacks[0], up=stacks[1], down=stacks[2], family="e4m3", device=torch.device("cpu"))
    for two_term in (False, True):
        packed = rw.prepare_rdna_window_moe_from_packed(bundles, two_term=two_term, warm=lambda *a: None)
        direct = rw.prepare_rdna_window_moe_from_units(gate, up, down, family="e4m3", device="cpu",
                                                       two_term=two_term, warm=lambda *a: None)
        assert packed.w13.scales.dtype == torch.uint8 and tuple(packed.w13.scales.shape) == (2, 2, 256, 2)
        pairs = list(zip(packed.named_tensors(), direct.named_tensors(), strict=True))
        assert all(a[0] == b[0] and torch.equal(a[1], b[1]) for a, b in pairs)
        assert packed.resident_bytes() == _mx_routed_price(gate, up, down, 128, two_term)


def test_routed_owner_serves_mx_on_rdna_and_the_class_dispatcher(monkeypatch):
    """E4M3 MX (#3147) serves on RDNA register-direct and the CUDA class dispatcher; the resident
    CUDA two-term owner has no MX kernel and refuses by name."""
    from tessera import regdirect_op
    from tessera.errors import GrammarError
    from tessera.serving import moe_route, rdna_target, rdna_window_dispatch, short_conv_profile

    calls = []
    monkeypatch.setattr(rdna_window_dispatch, "prepare_rdna_window_moe_from_packed",
                        lambda prepared, **kw: calls.append(kw["two_term"]) or "rdna")
    monkeypatch.setattr(regdirect_op, "ResidentRegDirect", lambda prepared, top_k: "regdirect", raising=False)
    monkeypatch.setattr(short_conv_profile, "install_short_conv_profile_output", lambda: None)

    def owner(scale, rdna, two_term):
        monkeypatch.setattr(rdna_target, "is_rdna_device", lambda device: rdna)
        bundle = SimpleNamespace(mx_scale_all=scale)
        stack = SimpleNamespace(gate=bundle, up=bundle, down=bundle, device=torch.device("cpu"),
                                adapter=lambda: "classes", native_owner=lambda: "owner")
        return moe_route._routed_owner(stack, two_term=two_term, top_k=2, prefix="m")

    mx = torch.zeros(4, dtype=torch.uint8)
    for two_term in (False, True):
        assert owner(mx, True, two_term) == ("rdna", "rdna")
        assert owner(None, False, two_term) == (("regdirect",) * 2 if two_term else ("classes", "owner"))
    assert calls == [False, True]
    assert owner(mx, False, False) == ("classes", "owner")
    with pytest.raises(GrammarError, match="m: the resident CUDA two-term routed launcher cannot execute E4M3 MX"):
        owner(mx, False, True)


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
@pytest.mark.parametrize("k", [128, 256])
def test_live_rdna_mx_routed_owner_matches_its_kernels_and_price(k, two_term):
    """gfx1201 serves a routed E4M3 MX stack from the grouped bundles a loader fills (#3147): the
    owner returns its kernels' bits at every M, one token alone reads the bits it reads in a batch,
    and the owner holds the bytes the exporter prices."""
    if _live_rdna() != "gfx1201":
        pytest.skip("gfx1201 is the RDNA MX tier; gfx1151 has none")
    from tessera import rdna_quant, rdna_regdirect
    from tessera.serving import rdna_window_dispatch as rw
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm

    device, experts, limit = torch.device("cuda:0"), 3, 2.5
    gate, up, down = ([_mx_unit(256, 256, k, seed + e, device) for e in range(experts)] for seed in (110, 120, 130))
    bundles = SimpleNamespace(gate=prepare_grouped_window_gemm(gate, quantizer=None),
                              up=prepare_grouped_window_gemm(up, quantizer=None),
                              down=prepare_grouped_window_gemm(down, quantizer=None), family="e4m3", device=device)
    owner = rw.prepare_rdna_window_moe_from_packed(bundles, two_term=two_term)
    assert owner.w13.scales.dtype == owner.w2.scales.dtype == torch.uint8
    assert owner.resident_bytes() == _mx_routed_price(gate, up, down, k, two_term)
    gen = torch.Generator().manual_seed(505)
    x_full, shared_full = (torch.randn((8, 256), generator=gen).bfloat16().to(device) for _ in range(2))
    ids = torch.tensor([[0, 2], [1, 0], [2, 1], [0, 1], [2, 0], [1, 2], [0, 2], [1, 0]],
                       dtype=torch.int32, device=device)
    weights = torch.rand((8, 2), generator=gen).to(device)
    quant = rdna_quant.e4m3_per_row_unfloored_t2 if two_term else rdna_quant.fp8_per_token_dynamic

    def project(stack, x, **kw):
        q = quant(x)
        low = dict(x_lo=q[2], a_scale_lo=q[3]) if two_term else {}
        return rdna_regdirect.forward(stack.wire, stack.tables, stack.scales, q[0], q[1], **low, **kw)

    served = {}
    for m in (1, 8):
        x, sh = x_full[:m].contiguous(), shared_full[:m].contiguous()
        got = owner(x, ids[:m], weights[:m], shared=sh, swiglu_limit=limit)
        rt = rdna_regdirect.route(ids[:m], weights[:m], experts)
        h = project(owner.w13, x, routing=rt, a_row_mode=0, mul_weight=False, limit=limit)
        r = project(owner.w2, h, routing=rt, a_row_mode=1, mul_weight=True)
        assert torch.isfinite(got).all()
        assert torch.equal(got, rdna_regdirect.token_sum(r, ids.shape[1], shared=sh))
        served[m] = got
    assert torch.equal(served[1], served[8][:1])


@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
@pytest.mark.parametrize("mx_first", [False, True], ids=["channel_mx", "mx_channel"])
def test_prepare_rdna_window_dense_refuses_mixed_channel_and_mx(monkeypatch, two_term, mx_first):
    """Direct RDNA dense preparation refuses mixed CHANNEL and E4M3 MX roles in either order (#3147)."""
    from tessera.errors import GrammarError
    from tessera.serving import rdna_dispatch, rdna_target, rdna_window_dispatch as rw

    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *_: "gfx1201")
    monkeypatch.setattr(rdna_dispatch, "require_rdna_device", lambda *_: "gfx1201")
    monkeypatch.setattr(rw, "_warm_window_extensions", lambda *_: None)
    channel = _mx_unit(256, 256, None, 31)
    mx = _mx_unit(256, 256, 256, 32)
    roles = [("a", mx), ("b", channel)] if mx_first else [("a", channel), ("b", mx)]
    with pytest.raises(GrammarError, match="cannot mix CHANNEL and E4M3 MX"):
        rw.prepare_rdna_window_dense(roles, family="e4m3", device="cpu", two_term=two_term, warm=lambda *_: None)
    with pytest.raises(GrammarError, match="cannot mix CHANNEL and E4M3 MX"):
        rdna_dispatch.prepare_rdna_dense_module(roles, family="e4m3", device="cpu", two_term=two_term)
