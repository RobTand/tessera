"""Manifest bytes must equal actual frozen native bundles, not decoded tiles."""
from types import SimpleNamespace
import pytest
import torch
from tessera import kernel_window_gemv as kg
from tessera.window_gemm import prepare_window_gemm
from tessera.serving.native_window import PreparedDenseNativeModule
from tessera.serving_parts import dense_resident_bytes_resident_mode
from tessera.window_geometry import TILE_ROWS
from window_pack_reference import cut_tail, pack_bitstream


@pytest.mark.parametrize('family', ['TESSERA_FP8', 'TESSERA_BF16'])
@pytest.mark.parametrize('rows,rates', [(513, (1, 3, 5, 8)), (512, (4, 4, 4)), (19, (2, 7))])
def test_manifest_counts_actual_native_kernel_inputs(family, rows, rates):
    """CPU reference packing drives the production bundle freezer unchanged."""
    value_family = family == 'TESSERA_BF16'
    bits = 14
    rep = pack_bitstream(torch.zeros((rows, len(rates)), dtype=torch.int64), rates)
    unit = kg.WindowGemvUnit(
        rep=rep, table=torch.zeros(1 << bits, dtype=torch.bfloat16),
        scale=torch.ones(rows, dtype=torch.float32), window_bits=bits, plan=kg.Plan(),
        codes_of_state=None if value_family else torch.zeros(1 << bits, dtype=torch.uint8),
        native=None if value_family else torch.zeros(256, dtype=torch.uint8),
        family='value' if value_family else 'e4m3')
    frozen = prepare_window_gemm(unit, quantizer=None)
    prepared = PreparedDenseNativeModule(
        [SimpleNamespace(name='q', rows=rows, bundle=frozen)], rows=rows,
        columns=len(rates), device=torch.device('cpu'), family=unit.family)
    # Both current routes keep this independent fp32 row-scale buffer.
    route_scale = prepared.row_scale()
    actual = prepared.packed_bytes() + route_scale.numel() * route_scale.element_size()
    role = {'rows': rows, 'cols': len(rates), 'rates': rates, 'window_bits': bits, 'tile_rows': TILE_ROWS}
    priced = dense_resident_bytes_resident_mode(family, rows, len(rates), native_roles=[role])
    assert priced == actual


def test_current_native_family_refuses_missing_layout():
    with pytest.raises(ValueError, match='native.*layout'):
        dense_resident_bytes_resident_mode('TESSERA_FP8', 512, 3)


@pytest.mark.parametrize('rows,rate,cols', [(32, 1, 256), (1056, 7, 256), (1024, 8, 512)])
def test_manifest_counts_native_e2m1_window_roles_and_shared_activation_scale(monkeypatch, rows, rate, cols):
    from tessera.compact_prep import WindowLutUnit
    from tessera import routed_fused_e2m1 as fp4
    from tessera.serving.residency import resident_storage_bytes

    spec = {'rows': rows, 'cols': cols, 'rates': (rate,) * cols,
            'arity': 2, 'half': 16, 'window_bits': 14, 'tile_rows': TILE_ROWS}
    priced = dense_resident_bytes_resident_mode(
        'TESSERA_NVFP4', 2 * rows, cols, native_roles=[spec, spec])
    # Only compiler loading is suppressed. The production role freezer and
    # CPU reference bit packing determine the actual retained allocations.
    monkeypatch.setattr(fp4, '_ext', lambda: None)
    gs = torch.tensor(2.0, dtype=torch.float32)
    units = []
    for global_scale in (1.0, 4.0):
        # The CUDA intake's layout: the last tile cut to whole items (tessera#2696).
        rep = cut_tail(pack_bitstream(torch.zeros((rows // 2, cols), dtype=torch.int64), (rate,) * cols),
                       fp4.e2m1_tail(rdna=False))
        unit = WindowLutUnit(
            rep=rep, codes=torch.zeros(1 << 14, dtype=torch.uint8),
            scale_plane=torch.zeros(rows * cols // 32, dtype=torch.uint8),
            scale_lut=torch.zeros(16, dtype=torch.uint8), global_scale=global_scale,
            window_bits=14, rows=rows, cols=cols, arity=2, half=16,
            initial_state=torch.ones(cols, dtype=torch.int32), row_offset=32)
        units.append(unit)
    roles = fp4.prepare_dense_roles(units, gs)
    actual = resident_storage_bytes(
        (f'{i}.{name}', value) for i, role in enumerate(roles)
        for name, value in role.named_tensors())
    assert priced == actual
    assert roles[0].ratio.item() == 0.5
    assert roles[1].ratio.item() == 2.0


@pytest.mark.parametrize('family', ['TESSERA_BF16', 'TESSERA_FP8'])
def test_rdna_dense_one_term_triton_fallback_prices_actual_prepared_bundle(family):
    """Fractional rungs change rate inside K=16 groups and serve on LANE_TRITON on RDNA."""
    from tessera.serving_parts import RDNA_PRICING_PLATFORMS

    value_family = family == 'TESSERA_BF16'
    rows, bits = 64, 14
    rates = (3, 4) * 16  # 3.5 bpp Bresenham schedule: fails RDNA K=16 group-constant rule -> LANE_TRITON
    rep = pack_bitstream(torch.zeros((rows, len(rates)), dtype=torch.int64), rates)
    unit = kg.WindowGemvUnit(
        rep=rep, table=torch.zeros(1 << bits, dtype=torch.bfloat16),
        scale=torch.ones(rows, dtype=torch.float32), window_bits=bits, plan=kg.Plan(),
        codes_of_state=None if value_family else torch.zeros(1 << bits, dtype=torch.uint8),
        native=None if value_family else torch.zeros(256, dtype=torch.uint8),
        family='value' if value_family else 'e4m3')
    frozen = prepare_window_gemm(unit, quantizer=None)
    prepared = PreparedDenseNativeModule(
        [SimpleNamespace(name='q', rows=rows, bundle=frozen)], rows=rows,
        columns=len(rates), device=torch.device('cpu'), family=unit.family)
    route_scale = prepared.row_scale()
    actual = prepared.packed_bytes() + route_scale.numel() * route_scale.element_size()
    role = {'rows': rows, 'cols': len(rates), 'rates': rates, 'window_bits': bits, 'tile_rows': TILE_ROWS}
    for platform in sorted(RDNA_PRICING_PLATFORMS):
        assert dense_resident_bytes_resident_mode(family, rows, len(rates), native_roles=[role], backend=platform) == actual
    # Two-term dense FP8 has no Triton fallback on RDNA and still refuses fractional rates.
    if family == 'TESSERA_FP8':
        with pytest.raises(ValueError, match='group|tile_rows'):
            dense_resident_bytes_resident_mode(
                family, rows, len(rates), native_roles=[role],
                backend='gfx1201', activation_contract='e4m3_per_row_unfloored_t2',
            )


@pytest.mark.parametrize('family,library,activation_contract,rows,rates', [
    ('TESSERA_FP8', 'e4m3mma', 'fp8_per_token_dynamic', 128, (4,) * 256),
    ('TESSERA_FP8', 'e4m3mma', 'e4m3_per_row_unfloored_t2', 128, (3, 4) * 128),
    ('TESSERA_FP8', 'e4m3', 'fp8_per_token_dynamic', 128, (4,) * 256),
    ('TESSERA_FP8', 'e4m3', 'e4m3_per_row_unfloored_t2', 128, (3, 4) * 128),
    ('TESSERA_BF16', 'value', 'bf16_unquantized', 128, (4,) * 256),
    ('TESSERA_BF16', 'value', 'bf16_unquantized', 128, (9,) * 128),
    ('TESSERA_BF16', 'value', 'bf16_unquantized', 516, (3, 4) * 128),
])
def test_lane_fused_retires_triton_planes_and_prices_exact_bytes(
        monkeypatch, family, library, activation_contract, rows, rates):
    """Core Principle 1 (#2257): LANE_FUSED retains only FusedDenseWindowRole tensors
    and matches dense_resident_bytes_resident_mode to the exact byte."""
    from tessera import routed_fused as rf
    from tessera.metadata import FP8_T2
    from tessera.serving.native_window import LANE_FUSED
    from tessera.serving.residency import resident_storage_bytes

    value_family = family == 'TESSERA_BF16'
    bits = 14
    cols = len(rates)
    rep = pack_bitstream(torch.zeros((rows, cols), dtype=torch.int64), rates)
    unit = kg.WindowGemvUnit(
        rep=rep, table=torch.zeros(1 << bits, dtype=torch.bfloat16),
        scale=torch.ones(rows, dtype=torch.float32), window_bits=bits, plan=kg.Plan(),
        codes_of_state=None if value_family else torch.zeros(1 << bits, dtype=torch.uint8),
        native=None if value_family else torch.zeros(256, dtype=torch.uint8),
        family='value' if value_family else 'e4m3')
    frozen = prepare_window_gemm(unit, quantizer=None)
    monkeypatch.setattr(rf, 'fused_dense_window_supported', lambda *_a, **_kw: None)
    monkeypatch.setattr(rf, '_ext', lambda _lib: None)
    monkeypatch.setattr(rf, 'library_for_device', lambda *_a, **_kw: library)
    fused_role = rf.prepare_dense_role(frozen, two_term=(activation_contract == FP8_T2))
    prepared = PreparedDenseNativeModule(
        [SimpleNamespace(name='q', rows=rows, bundle=frozen)], rows=rows,
        columns=cols, device=torch.device('cpu'), family=unit.family,
        lane=LANE_FUSED, fused_roles=[fused_role], two_term=(activation_contract == FP8_T2))

    named = dict(prepared.named_tensors())
    expected_keys = {
        'roles.0.words', 'roles.0.init', 'roles.0.wscale',
        'roles.0.fused_table16', 'roles.0.fused_has_init',
        'roles.0.fused_runs', 'roles.0.fused_bdesc',
    }
    retired_keys = {'roles.0.table', 'roles.0.codes', 'roles.0.native', 'roles.0.runs', 'roles.0.perm'}
    assert set(named) == expected_keys
    assert set(named).isdisjoint(retired_keys)
    assert resident_storage_bytes(named.items()) == prepared.packed_bytes()

    route_scale = prepared.row_scale()
    actual = resident_storage_bytes([*named.items(), ('route_scale', route_scale)])
    assert actual == prepared.packed_bytes() + route_scale.numel() * route_scale.element_size()
    role = {'rows': rows, 'cols': cols, 'rates': rates, 'window_bits': bits, 'tile_rows': TILE_ROWS}
    priced = dense_resident_bytes_resident_mode(
        family, rows, cols, native_roles=[role],
        activation_contract=activation_contract, native_library=library,
    )
    assert priced == actual


@pytest.mark.parametrize('family,library', [
    ('TESSERA_FP8', 'e4m3mma'),
    ('TESSERA_FP8', 'e4m3'),
    ('TESSERA_BF16', 'value'),
])
def test_lane_fused_releases_triton_planes_for_gc_and_decodes_via_fused_role(monkeypatch, family, library):
    """Retired Triton-only planes are unreachable after LANE_FUSED construction,
    and decode helpers (e4m3_prefill / projection_routes) run through FusedDenseWindowRole."""
    import gc
    import weakref
    from tessera import routed_fused as rf
    from tessera.serving import e4m3_prefill
    from tessera.serving.native_window import LANE_FUSED
    from tessera.serving.residency import resident_storage_bytes

    value_family = family == 'TESSERA_BF16'
    bits, rows, cols = 14, 128, 256
    rates = (3, 4) * 128

    def build():
        monkeypatch.setattr(rf, 'fused_dense_window_supported', lambda *_a, **_kw: None)
        monkeypatch.setattr(rf, '_ext', lambda _lib: None)
        monkeypatch.setattr(rf, 'library_for_device', lambda *_a, **_kw: library)
        raw_roles, fused_roles, refs = [], [], {}
        for role_name in ('gate', 'up'):
            rep = pack_bitstream(torch.zeros((rows, cols), dtype=torch.int64), rates)
            unit = kg.WindowGemvUnit(
                rep=rep, table=torch.zeros(1 << bits, dtype=torch.bfloat16),
                scale=torch.full((rows,), 2.0, dtype=torch.float32), window_bits=bits, plan=kg.Plan(),
                codes_of_state=None if value_family else torch.zeros(1 << bits, dtype=torch.uint8),
                native=None if value_family else torch.zeros(256, dtype=torch.uint8),
                family='value' if value_family else 'e4m3')
            frozen = prepare_window_gemm(unit, quantizer=None)
            fused_roles.append(rf.prepare_dense_role(frozen))
            raw_roles.append(SimpleNamespace(name=role_name, rows=rows, bundle=frozen))
            refs[f'{role_name}.table'] = weakref.ref(frozen.table)
            refs[f'{role_name}.runs'] = weakref.ref(frozen.runs)
            refs[f'{role_name}.perm'] = weakref.ref(frozen.perm)
            if not value_family:
                refs[f'{role_name}.codes'] = weakref.ref(frozen.codes)
                refs[f'{role_name}.native'] = weakref.ref(frozen.native)
        mod = PreparedDenseNativeModule(
            raw_roles,
            rows=2 * rows, columns=cols, device=torch.device('cpu'),
            family='value' if value_family else 'e4m3',
            lane=LANE_FUSED, fused_roles=fused_roles,
        )
        return mod, refs

    prepared, refs = build()
    gc.collect()
    for name, ref in refs.items():
        assert ref() is None, f"retired Triton tensor {name!r} remained alive on LANE_FUSED"

    route_scale = prepared.row_scale()
    actual = resident_storage_bytes([*prepared.named_tensors(), ('route_scale', route_scale)])
    role = {'rows': rows, 'cols': cols, 'rates': rates, 'window_bits': bits, 'tile_rows': TILE_ROWS}
    priced = dense_resident_bytes_resident_mode(
        family, 2 * rows, cols, native_roles=[role, role], native_library=library)
    assert priced == actual

    # Explicit LANE_TRITON opt-out and RDNA LANE_TRITON fallback (128x256 alternating rates
    # would be fused-eligible on CUDA, but RDNA falls back to LANE_TRITON).
    triton_price = dense_resident_bytes_resident_mode(
        family, 2 * rows, cols, native_roles=[role, role], lane='triton')
    rdna_fallback = dense_resident_bytes_resident_mode(
        family, 2 * rows, cols, native_roles=[role, role], backend='gfx1201')
    assert triton_price == rdna_fallback != priced

    # Verify FusedDenseWindowRole.__call__ / with_unit_scale and decode_e4m3
    # run through dense_forward (no Triton bundle dependency on LANE_FUSED).
    calls = []

    def fake_dense_forward(role_arg, x, a_scale, out, counter, *, zeroed=False):
        calls.append((role_arg.library, tuple(x.shape), a_scale is not None, bool((role_arg.wscale == 1).all())))
        out.fill_(1.5)

    monkeypatch.setattr(rf, 'dense_forward', fake_dense_forward)
    if value_family:
        role_unit = prepared.role_bundles[0].with_unit_scale()
        y = role_unit(torch.eye(cols, dtype=torch.bfloat16))
        assert y.shape == (cols, rows) and y.dtype == torch.bfloat16
        assert torch.equal(y.t().float() * prepared.role_bundles[0].scale[:, None],
                           torch.full((rows, cols), 3.0, dtype=torch.float32))
        assert calls == [('value', (cols, cols), False, True)]
    else:
        dec = e4m3_prefill.decode_e4m3(prepared, chunk=128)
        assert dec.weight.shape == (2 * rows, cols) and dec.weight.dtype == torch.float8_e4m3fn
        assert torch.equal(dec.weight.float(), torch.full((2 * rows, cols), 1.5))
        assert torch.equal(dec.scale, torch.full((2 * rows,), 2.0))
        assert calls == [(library, (128, cols), True, True)] * 4
