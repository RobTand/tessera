"""Class table ownership and LUT scale bytes on the wire and in memory."""
from dataclasses import replace

import pytest

from tessera import expert_classes as ec, manifest, resident_pricing as price
from tessera.calculator import terminal_rate
from tessera.table_plan import rdna_table_bank_plan, routed_table_plan

A, B = "a" * 64, "b" * 64
NV = "TESSERA_NVFP4"


def _groups(gate, up, down):
    return {"w13": list(map(list, zip(gate, up))), "w2": [[k] for k in down]}


def _classes(*sizes):
    end = 0
    result = []
    for q, size in enumerate(sizes, 3):
        result.append(dict(start=end, end=end + size, q256={"w13": [256*q]*2, "w2": [256*q]}))
        end += size
    return result


def _layouts(keys, **fields):
    return [dict(projection=p, group="w2" if p == "down_proj" else "w13",
                 expert=e, table_sha256=k, **fields)
            for p, row in zip(price.ROUTED_LUT_PROJECTIONS, keys) for e, k in enumerate(row)]


def test_equal_rungs_partition_by_each_table_then_original_id():
    q = _groups(*[[512] * 4] * 3)
    assert ec.build_expert_metadata(q) == dict(expert_ids=list(range(4)), expert_classes=[
        dict(start=0, end=4, q256={"w13": [512, 512], "w2": [512]})])
    for p in range(3):
        rows = [[A] * 4 for _ in range(3)]
        rows[p] = [B, A, B, A]
        meta = ec.build_expert_metadata(q, table_keys=_groups(*rows))
        assert meta["expert_ids"] == [1, 3, 0, 2]
        assert [(c["start"], c["end"]) for c in meta["expert_classes"]] == [(0, 2), (2, 4)]
        stored = _groups(*[sorted(row) for row in rows])
        assert ec.normalize_expert_metadata(**meta, group_q256=q, table_keys=stored) == meta
        with pytest.raises(ValueError, match="table_keys"):
            ec.normalize_expert_metadata(**meta, group_q256=q, table_keys=_groups(*rows))
        with pytest.raises(ValueError, match="table_keys"):
            ec.normalize_expert_classes([meta["expert_classes"][0], dict(_classes(2, 2)[1])], 4)


def test_bad_table_keys_refuse_by_name():
    q = _groups([512], [512], [512])
    for bad in (None, A, [A], [A, A, B], [A, True], [A, "a"*63], [A, "G"*64]):
        with pytest.raises(ValueError, match="table_keys"):
            ec.build_expert_metadata(q, table_keys={"w13": [bad], "w2": [[A]]})
    for bad in ({}, _groups([A, B], [A, B], [A, B]), {"w13": [[A, B]], "w2": []}):
        with pytest.raises(ValueError, match="table_keys"):
            ec.build_expert_metadata(q, table_keys=bad)


def test_class_plan_counts_physical_rows_and_preserves_the_unclassed_plan():
    ab = (A,) * 192 + (B,) * 192
    keys = [ab] * 3
    old = ((384, 0),) * 3
    assert routed_table_plan(keys) == old
    assert routed_table_plan(keys, expert_classes=_classes(384)) == old
    assert routed_table_plan(keys, expert_classes=_classes(192, 192)) == ((1, 0),) * 3 + ((1, 3),) * 3
    opts = dict(element_bytes=1, table_plan=routed_table_plan)
    for key, count in ((ab, 2), ((A,) * 384, 1)):
        layouts = _layouts([key] * 3)
        assert price.held_table_bytes(layouts, 384, expert_classes=_classes(192, 192), **opts) == count << 14
    # Three different nonconstant sequences require at least three classes for two keys.
    keys = [[B if e // 128 == p else A for e in range(384)] for p in range(3)]
    layouts = _layouts(keys, rows=128, cols=64, rates=[4] * 64, window_bits=14)
    before = price.held_table_bytes(layouts, 384, **opts)
    after = price.held_table_bytes(layouts, 384, expert_classes=_classes(128, 128, 128), **opts)
    assert (40 * before, 40 * after) == (737_280 * 1024, 1_280 * 1024)
    assert after * 500 < before
    stack = dict(tile_rows=512, table_element_bytes=1, table_plan=routed_table_plan)
    legacy = price.lut_stack_resident_bytes(NV, 384, layouts, **stack)
    split = price.lut_stack_resident_bytes(NV, 384, layouts, expert_classes=_classes(128, 128, 128), **stack)
    assert (legacy[0] - split[0], legacy[1] - split[1]) == (0, before - after)


def test_class_plan_preserves_nonuniform_rows_and_rejects_missing_experts():
    keys = [[A, B, A, B], [B, B, A, A], [B, B, B, B]]
    assert routed_table_plan(keys, expert_classes=_classes(2, 2)) == (
        (2, 0), (1, 1), (1, 1), (2, 0), (1, 4), (1, 1))
    for classes in ([], _classes(3), _classes(2, 0, 2), [dict(_classes(4)[0], start=True)]):
        with pytest.raises(ValueError, match="class"):
            routed_table_plan(keys, expert_classes=classes)


@pytest.mark.parametrize("family", ["value", "e2m1"])
def test_class_launch_broadcasts_only_its_own_table(monkeypatch, family):
    torch = pytest.importorskip("torch")
    from routed_window_classes_support import allow_cpu, descriptors, projection
    from tessera import routed_fused as rf, routed_fused_e2m1 as fe

    classes = descriptors()
    if family == "value":
        allow_cpu(monkeypatch)
        b = projection()
        b.table_all[2:] = 1
        owner = rf.FusedRoutedWindowMoE.from_bundles(b, b, b, expert_classes=classes)
        operands = [(c.table_gate, c.table_up, c.table_down) for c in owner.classes]
    else:
        b = _paired_projection(monkeypatch)
        owner = fe.FusedRoutedE2M1MoE.from_bundles(b, b, b, expert_classes=classes, two_term_act=True)
        operands = [(c.gate.codes, c.up.codes, c.down.codes) for c in owner.classes]
    for i, (gate, up, down) in enumerate(operands):
        assert gate.shape == (1, 1 << 14)
        assert gate is up is down
        assert torch.all((gate.view(torch.bfloat16) if family == "value" else gate) == i)
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for row in operands for t in row}
    assert sum(storages.values()) == 2 * gate.nbytes


def _paired_projection(monkeypatch):
    import torch
    from routed_window_classes_support import projection
    from tessera import routed_fused_e2m1 as fe

    monkeypatch.setattr(fe, "fused_routed_e2m1_supported", lambda *_: None)
    monkeypatch.setattr(fe, "_ext", lambda: None)
    b = replace(projection((6, 6, 8, 8), family="e2m1", cols=256, rows=256),
                scale_plane_all=torch.zeros(4, 2048, dtype=torch.uint8),
                scale_lut_all=torch.zeros(4, 16, dtype=torch.uint8), global_all=torch.ones(4))
    b.codes_all[:2] = 0
    b.codes_all[2:] = 1
    return b


def test_crossed_tables_cannot_rebuild_as_a_single_broadcast(monkeypatch):
    pytest.importorskip("torch")
    from tessera import routed_fused_e2m1 as fe
    from routed_window_classes_support import descriptors

    gate = _paired_projection(monkeypatch)
    up = replace(gate, codes_all=gate.codes_all.flip(0))
    build = fe.FusedRoutedE2M1MoE.from_bundles
    owner = build(gate, up, gate, expert_classes=descriptors(), two_term_act=True)
    first, second = owner.classes
    assert first.gate.codes is second.up.codes
    assert first.up.codes is second.gate.codes
    # One physical row in each bank is not a stack-wide broadcast.
    for part in (owner.gate, owner.up, owner.down):
        assert part.codes_all is None
    for tensors in (owner.named_tensors(), owner.named_tables()):
        held = {t.untyped_storage().data_ptr() for _, t in tensors}
        assert {first.gate.codes.data_ptr(), first.up.codes.data_ptr()} <= held
    with pytest.raises(fe.GrammarError, match="codes_all"):
        build(owner.gate, owner.up, owner.down, expert_classes=descriptors(), two_term_act=True)


def test_three_class_banks_match_the_384_expert_price():
    torch = pytest.importorskip("torch")
    from tessera import routed_fused as rf

    classes = _classes(128, 128, 128)
    rows = torch.arange(384) // 128
    tables = [(rows == p).byte()[:, None].expand(-1, rf.TABLE_ENTRIES).clone() for p in range(3)]
    stacks, views = rf.class_table_banks(tables, 384, classes)
    assert stacks == (None, None, None)
    keys = [[B if flag else A for flag in t[:, 0].tolist()] for t in tables]
    physical = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for row in views for t in row}
    assert sum(physical.values()) == 2 << 14
    assert price.held_table_bytes(_layouts(keys), 384, element_bytes=1, table_plan=routed_table_plan,
                                  expert_classes=classes) == sum(physical.values())
    for i, row in enumerate(views):
        for p, table in enumerate(row):
            assert table.shape == (1, rf.TABLE_ENTRIES)
            assert table is views[0][0 if i == p else 1]
            assert torch.equal(table.expand(128, -1), tables[p][i*128:(i+1)*128])


def _unit(rows, cols, **kwargs):
    return price.routed_window_unit_resident_bytes(NV, rows, cols, (4,) * cols,
                                                   tile_rows=512, window_bits=14, **kwargs)


def test_routed_scale_savings_and_wire_bytes():
    rows, cols = 5120, 2304
    base = _unit(rows, cols)
    savings = {16: 0, 32: 8_493_465_600, 64: 12_740_198_400, 128: 14_863_564_800, 256: 15_925_248_000}
    assert tuple(savings) == price.SCALE_GROUP_KS == manifest.SCALE_GROUP_KS
    for half, saved in savings.items():
        unit = _unit(rows, cols, half=half)
        assert (base - unit) * 40 * 384 * 3 == saved
        for n, k in ((rows, cols), (256, 3 * half)):
            opts = dict(with_scale_base=False, arity=2, window_bits=14, cap=8, half_weights=half)
            body = terminal_rate(1024, n, k, **opts)
            rate = terminal_rate(1024, n, k, with_scale_refine=True, **opts)
            scale = (rate - body) * n * k / 8
            assert scale == n * k // (2 * half)
            assert _unit(n, k, half=half) == n * k // 4 + scale + 16 + 4 + 16 + k * 8 + 16


def test_calculator_validates_the_wire_geometry():
    for group, half in ((32, 16), (32, 32), (64, 64), (128, 128), (256, 256)):
        rate = terminal_rate(512, 256, 768, group_weights=group, half_weights=half,
                             with_scale_base=False, with_scale_refine=True)
        assert rate == 2 + 4 / half
    for group, half in ((64, 16), (128, 64), (256, 128)):
        assert terminal_rate(512, 256, 1024, group_weights=group, half_weights=half) == 2 + 8 / group
        with pytest.raises(ValueError, match="group|half"):
            terminal_rate(512, 256, 1024, group_weights=group, half_weights=half,
                          with_scale_base=False, with_scale_refine=True)
    for group, half in ((32, 64), (16, 16), (32, 8), (32., 32), (32, 16.), (64, 128), (32, 128), (512, 512)):
        with pytest.raises(ValueError, match="group|half"):
            terminal_rate(512, 256, 1024, group_weights=group, half_weights=half)
    with pytest.raises(ValueError, match="columns"):
        terminal_rate(512, 256, 192, group_weights=128)


def test_invalid_scale_width_and_partial_groups_refuse():
    for half, cols in ((True, 64), (16., 64), (0, 64), (8, 64), (48, 96), (16, 24), (32, 48), (64, 96)):
        with pytest.raises(ValueError, match="half|columns"):
            _unit(256, cols, half=half)
        with pytest.raises(ValueError, match="half|columns"):
            terminal_rate(512, 256, cols, half_weights=half, with_scale_base=False, with_scale_refine=True)


def test_stack_prices_use_each_projection_width_and_rdna_tile_padding():
    layouts = _layouts([[A] * 2] * 3, rows=96, cols=128, rates=[4] * 128, window_bits=14)
    def cuda(parts):
        return price.lut_stack_resident_bytes(NV, 2, parts, tile_rows=512, table_element_bytes=1,
                                               table_plan=routed_table_plan)
    def rdna(parts):
        return price.rdna_routed_stack_resident_bytes(NV, 2, parts, backend="gfx1201",
                                                       table_plan=rdna_table_bank_plan)
    mixed = [dict(p, half=32 if p["group"] == "w13" else 64) for p in layouts]
    for price_stack, rows in ((cuda, 96), (rdna, 128)):
        before, extra = price_stack(layouts)
        after, same = price_stack(mixed)
        assert (before - after, extra - same) == (rows * (4 * 2 + 2 * 3), 0)
    with pytest.raises(ValueError, match="half|shape"):
        rdna([dict(mixed[0], half=64), *mixed[1:]])


def test_tied_vocabulary_prices_the_manifest_half(tmp_path):
    pytest.importorskip("torch")
    from _tied_vocab import CONFIG, KEY, source
    from tessera import embedding_export as ee

    weight = source(tmp_path)
    plan = ee.plan_embedding(tmp_path, {"model.safetensors": [KEY]}, CONFIG,
                             dict(grid="E2M1x2", q256=896), 2, platform="gfx1201")
    prices = []
    for group, half in ((32, 16), (32, 32), (64, 64)):
        exported = ee.encode_linear(weight.float(), grid=plan.grid, q256=plan.q256, name=KEY,
                                    group=group, half=half, scale_refit=0, **ee._recipe_kwargs(plan.recipe))
        meta = ee.parse_unit_metadata(exported.blob)
        assert meta.manifest.geometry.half_weights == half
        assert terminal_rate(plan.q256 * plan.grid.arity, *weight.shape, with_scale_base=False,
                             with_scale_refine=True, arity=plan.grid.arity, cap=plan.grid.payload_bits,
                             window_bits=meta.manifest.window_bits, half_weights=half) == meta.terminal.exact_bpp
        _, _, record, _ = ee.pack_embedding(exported, plan, fit_tp=2, stock_twin=False)
        prices.append([record["resident_bytes_resident_mode"], *record["resident_bytes_by_rank"]])
    assert [a - b for a, b, _ in zip(*prices)] == [128, 64, 64]
    assert [a - c for a, _, c in zip(*prices)] == [192, 96, 96]
