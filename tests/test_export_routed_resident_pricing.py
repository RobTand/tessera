"""Native class residency: retained storage, selected tables and per-rank items.

The paired owner test composes real CPU tables and descriptors. Only CUDA
admission, extension loading and stream/event resources are mocked; it never
executes a CPU serving substitute or reuses the owner's byte-counting walker.
"""
from __future__ import annotations

import fcntl
import importlib
import json
from functools import cache, partial
from types import SimpleNamespace

import hashlib

import pytest

from _serving_wire import legacy_export

torch = pytest.importorskip("torch")

from tessera import kernel_window_gemv as kg
from tessera import routed_fused, serving_parts
from tessera.compact_prep import parse_compact_expert
from tessera.expert_classes import build_expert_metadata, inverse_expert_ids
from tessera.grammar import bresenham_rate_schedule, root_from_q256
from tessera.serving.scheme import MOE_GROUPS, MOE_GROUP_PROJECTIONS
from tessera.window_geometry import TILE_ROWS
from window_pack_reference import cut_tail, pack_bitstream

export = importlib.import_module("tessera.export_serving")
WINDOW_BITS = routed_fused.WINDOW_BITS
FAMILY_OF = {"TESSERA_BF16": "value", "TESSERA_FP8": "e4m3"}
import export_moe_write_support as moe_write
safetensors_torch = pytest.importorskip("safetensors.torch")
STACK = moe_write.STACK
#: One content-keyed trellis memo per process: an export for another target or table seed reuses
#: the solver's own states and ``nonfinite``, so each wire stays bit-identical.
_identical_trellis_solves = cache(moe_write._cpu_trellis_memo)
RATE_4 = 4
HIDDEN, INTER, EXPERTS, FIT_TP = moe_write.HIDDEN, 256, 2, 2
fused_routed_unit_shape_refusal = routed_fused.fused_routed_unit_shape_refusal

routed_fused_unit_bytes = serving_parts.routed_fused_unit_bytes
routed_window_unit_resident_bytes = serving_parts.routed_window_unit_resident_bytes
vocab_parallel_rows = serving_parts.vocab_parallel_rows


def _preparation_part_bytes(experts):
    return 8 * (experts + 1)


def _slot_bytes(family: str, units: list, experts: int) -> int:
    """Raw preparation planes before the native owner retires its input metadata.

    The int64 run offsets hold E + 1 entries per projection.
    This control is not a current serving price.
    """
    unit = units[0]
    rep = unit.rep
    per_expert = (rep.words.numel() * 4 + rep.runs.numel() * 4 + unit.scale.numel() * 4
                  + rep.perm.numel() * 4 + rep.cols * 4        # words, runs, scale, perm, init
                  + 4 * 4)                                     # tile_words, total_words, has_init, word_off
    if family == "value":
        per_expert += unit.table.numel() * 2
    else:
        per_expert += unit.codes_of_state.numel() + unit.native.numel()
    for other in units[1:]:
        assert (other.rep.words.numel(), other.rep.runs.shape, other.rows, other.cols) == (
            rep.words.numel(), rep.runs.shape, unit.rows, unit.cols), "one layout per part"
    return experts * per_expert + 8 * (experts + 1)


def _reference_bytes(family: str, units_by_part: dict, experts: int) -> int:
    """Raw preparation tensors before the native owner retires its input planes."""
    total = 0
    for group in MOE_GROUPS:
        for part in MOE_GROUP_PROJECTIONS[group]:
            total += _slot_bytes(family, [units_by_part[(group, part, e)] for e in range(experts)],
                                 experts)
    return total


def _prepared_axes(family, units, experts):
    from tessera.native_window_moe import WindowUnitAxis

    axes = {group: WindowUnitAxis(experts, roles, family=family, word_runs={
        role: [(units[group, role, expert].rep.words.numel(),
                units[group, role, expert].rep.runs.shape[0]) for expert in range(experts)]
        for role in roles}) for group, roles in MOE_GROUP_PROJECTIONS.items()}
    for (group, part, expert), unit in units.items():
        axes[group].put(part, expert, unit)
    return {group: axis.finish() for group, axis in axes.items()}


def _prepared_stack(family, units, experts, expert_classes):
    from tessera.native_window_moe import PackedWindowMoeBundles
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm_from_soa

    soa = _prepared_axes(family, units, experts)

    def bundle(group, part):
        slot = soa[group][part]
        return prepare_grouped_window_gemm_from_soa(words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"],
        native_all=slot["native"], scale_all=slot["scale"], runs_all=slot["runs"],
        init_all=slot["init"], has_init=slot["has_init"], word_off=slot["word_off"],
        tile_words=slot["tile_words"], total_words=slot["total_words"],
        run_off=slot["run_off"], perm_all=slot["perm"], rows=slot["rows"],
        cols=slot["cols"], experts=experts, window_bits=slot["window_bits"],
        family=family)

    return PackedWindowMoeBundles(
        gate=bundle("w13", "gate_proj"), up=bundle("w13", "up_proj"),
        down=bundle("w2", "down_proj"), family=family, expert_classes=expert_classes)


@pytest.fixture
def native_cpu_control(monkeypatch):
    # Compose real CPU tables. Do not execute a CPU serving substitute.
    monkeypatch.setattr(routed_fused, "fused_routed_window_supported", lambda *_args: None)
    monkeypatch.setattr(routed_fused, "_ext", lambda _library: SimpleNamespace())


def _native_runtime_bytes(family, units, experts, metadata, library):
    packed = _prepared_stack(family, units, experts, metadata["expert_classes"])
    adapter = packed.adapter()
    assert adapter.library == library
    inverse = torch.tensor(inverse_expert_ids(metadata["expert_ids"]), dtype=torch.int32)
    return _distinct_storage_bytes(
        [tensor for _name, tensor in packed.native_owner().named_tensors()] + [inverse])


def _served_row(unit):
    """The bytes the routed lane serves for ``unit``: bf16 values or ``native[codes]``."""
    row = unit.table if unit.family == "value" else unit.native[unit.codes_of_state.long()]
    return row.contiguous().view(torch.uint8).numpy().tobytes()


def _native_reference_bytes(units, experts, metadata, library):
    """Per-unit planes and descriptors, each distinct table once and each held index (tessera#3212)."""
    element_bytes = 1 if routed_fused.library_mma8(library) else 2
    keys = {}
    for (group, part, expert), unit in sorted(units.items()):
        keys.setdefault((group, part), []).append(_served_row(unit))
    held = routed_fused.routed_table_bank_plan(keys.values(), expert_classes=metadata["expert_classes"])
    return (sum(_retained_unit_bytes(unit) + 4 * 8 + 4 * routed_fused.BDESC_INTS * (unit.cols // routed_fused.BK)
                for unit in units.values()) + held.bank_rows * (1 << WINDOW_BITS) * element_bytes
            + 4 * held.index_ints + 4 * experts)


def _unit(family, rows, rates, bits=WINDOW_BITS, row=None):
    """A zero-weight unit; ``row`` is its served table bytes (zeros by default)."""
    value = family == "value"
    row = torch.zeros((1 << bits) * (2 if value else 1), dtype=torch.uint8) if row is None else row
    return kg.WindowGemvUnit(
        rep=pack_bitstream(torch.zeros((rows, len(rates)), dtype=torch.int64), rates),
        table=row.view(torch.bfloat16) if value else torch.zeros(1 << bits, dtype=torch.bfloat16),
        scale=torch.ones(rows, dtype=torch.float32), window_bits=bits, plan=kg.Plan(),
        codes_of_state=None if value else row.clone(),
        native=None if value else torch.arange(256, dtype=torch.int32).to(torch.uint8),
        family=family, initial_state=torch.zeros(len(rates), dtype=torch.int32))


def _table_row(family, tables, group, part, expert):
    """The served table bytes of one unit: zero, or ``k`` in every byte."""
    k = {"one": 0, "per_expert": expert,
         "per_projection": ("gate_proj", "up_proj", "down_proj").index(part)}[tables]
    return torch.full(((1 << WINDOW_BITS) * (2 if family == "value" else 1),), k, dtype=torch.uint8)


def _retained_unit_bytes(unit):
    return (unit.rep.words.numel() * unit.rep.words.element_size()
            + unit.scale.numel() * unit.scale.element_size()
            + unit.initial_state.numel() * unit.initial_state.element_size() + 4)


@pytest.mark.parametrize("family,rows,rates", [
    ("TESSERA_BF16", 128, (4,) * 128),
    ("TESSERA_FP8", 64, (3, 4) * 64),
    ("TESSERA_FP8", 1024, (4,) * 256),
])
def test_native_unit_price_counts_retained_planes_only(family, rows, rates):
    unit = _unit(FAMILY_OF[family], rows, rates)
    priced = serving_parts.routed_window_unit_resident_bytes(
        family, rows, len(rates), rates, window_bits=WINDOW_BITS, tile_rows=TILE_ROWS)
    assert priced == _retained_unit_bytes(unit)


def test_unit_pricing_refuses_malformed_fields():
    for kwargs in ({"window_bits": 0}, {"cols": 3}, {"family": "unknown"}):
        arguments = dict(family="TESSERA_FP8", rows=128, cols=128, rates=(4,) * 128,
                         window_bits=WINDOW_BITS, tile_rows=TILE_ROWS)
        arguments.update(kwargs)
        with pytest.raises(ValueError):
            serving_parts.routed_window_unit_resident_bytes(**arguments)


def test_default_e4m3_mma_table_price_is_one_byte(monkeypatch):
    monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, "e4m3")
    library = routed_fused.library_for("e4m3")
    assert serving_parts.routed_fused_table_bytes(WINDOW_BITS, element_bytes=1 if routed_fused.library_mma8(library) else 2) == 1 << WINDOW_BITS


@pytest.mark.parametrize("family,choice,element_bytes", [
    ("value", "e4m3", 2), ("e4m3", "e4m3", 1), ("e4m3", "f16", 2),
])
def test_fused_unit_pricing_uses_selected_table_and_descriptor_geometry(monkeypatch, family, choice, element_bytes):
    monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, choice)
    library = routed_fused.library_for(family)
    for columns in (128, 4096):
        (runs, _) = routed_fused.run_pair(torch.tensor([[4, 0, columns, 0]], dtype=torch.int32), columns)
        expected = ((1 << WINDOW_BITS) * element_bytes + runs.numel() * runs.element_size()
                    + (columns // routed_fused.BK) * routed_fused.BDESC_INTS * 4)
        assert serving_parts.routed_fused_unit_bytes(WINDOW_BITS, columns, table_element_bytes=1 if routed_fused.library_mma8(library) else 2) == expected
    with pytest.raises(ValueError, match="column"):
        serving_parts.routed_fused_unit_bytes(WINDOW_BITS, 100, table_element_bytes=1 if routed_fused.library_mma8(library) else 2)


def _stack_layouts(rungs, *, tp_size=1, tp_rank=0):
    layouts = []
    units = {}
    for group, projections in MOE_GROUP_PROJECTIONS.items():
        rows, columns = (512, 128) if group == "w13" else (128, 512)
        for projection in projections:
            for expert, rung in enumerate(rungs):
                rates = bresenham_rate_schedule(root_from_q256(rung), columns, cap=8)
                full = {"group": group, "projection": projection, "expert": expert, "rows": rows,
                        "cols": columns, "rates": rates, "window_bits": WINDOW_BITS,
                        "table_sha256": hashlib.sha256(bytes(1 << WINDOW_BITS)).hexdigest()}
                layouts.append(full)
                units[group, projection, expert] = export.routed_unit_rank_cut(full, tp_size, tp_rank)
    matrices = {"w13": [[q, q] for q in rungs], "w2": [[q] for q in rungs]}
    return layouts, units, build_expert_metadata(matrices)


@pytest.mark.parametrize("family,choice,element_bytes", [
    ("TESSERA_BF16", "e4m3", 2), ("TESSERA_FP8", "e4m3", 1), ("TESSERA_FP8", "f16", 2),
])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_different_expert_class_schedules_retain_all_native_storage(monkeypatch, family, choice, element_bytes, tp_size):
    monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, choice)
    library = routed_fused.library_for(FAMILY_OF[family])
    layouts, cuts, metadata = _stack_layouts((896, 1024), tp_size=tp_size)
    priced = export.routed_stack_resident_bytes(
        family, 2, layouts, expert_classes=metadata["expert_classes"], native_library=library,
        tp_size=tp_size, tp_rank=0)
    # Every unit serves one zero table: the stack holds it once.
    planes, tables = 0, (1 << WINDOW_BITS) * element_bytes
    for cut in cuts.values():
        unit = _unit(FAMILY_OF[family], cut["rows"], cut["rates"])
        planes += _retained_unit_bytes(unit)
        tables += 4 * 8 + 4 * routed_fused.BDESC_INTS * (cut["cols"] // routed_fused.BK)
    assert priced == (planes, tables + 4 * 2)


def _distinct_storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        storages[key] = storage.nbytes()
    return sum(storages.values())


@pytest.mark.parametrize("family,choice,element_bytes", [
    ("TESSERA_BF16", "e4m3", 2), ("TESSERA_FP8", "e4m3", 1), ("TESSERA_FP8", "f16", 2),
])
@pytest.mark.parametrize("rungs", [(1024, 1024), (896, 1024)])
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("tables", ["one", "per_expert", "per_projection"])
def test_actual_native_owner_matches_exported_accounting(monkeypatch, native_cpu_control, family, choice, element_bytes, rungs, tp_size, tables):
    """The owner's retained bytes equal the exporter's price, with one table
    for the stack, one per expert, or one per projection (tessera#2560)."""
    monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, choice)
    lane = FAMILY_OF[family]
    layouts, cuts, metadata = _stack_layouts(rungs, tp_size=tp_size)
    rows = {key: _table_row(lane, tables, *key) for key in cuts}
    for layout in layouts:
        key = layout["group"], layout["projection"], layout["expert"]
        layout["table_sha256"] = hashlib.sha256(rows[key].numpy().tobytes()).hexdigest()
    units = {key: _unit(lane, cut["rows"], cut["rates"], row=rows[key]) for key, cut in cuts.items()}
    packed = _prepared_stack(lane, units, 2, metadata["expert_classes"])
    adapter = packed.adapter()
    native = packed.native_owner()
    assert all(table.element_size() == element_bytes
               for table in (adapter.table_gate, adapter.table_up, adapter.table_down))
    inverse = torch.tensor(inverse_expert_ids(metadata["expert_ids"]), dtype=torch.int32)
    actual = _distinct_storage_bytes([tensor for _name, tensor in native.named_tensors()] + [inverse])
    priced = export.routed_stack_resident_bytes(
        family, 2, layouts, expert_classes=metadata["expert_classes"], native_library=adapter.library,
        tp_size=tp_size, tp_rank=0)
    assert sum(priced) == actual


def test_fused_shape_predicate_reads_native_geometry_and_schedule():
    ok = dict(rows=128, cols=128, rates=(4,) * 128, window_bits=WINDOW_BITS)
    assert routed_fused.fused_routed_unit_shape_refusal("e4m3", "gate", **ok) is None
    assert routed_fused.fused_routed_unit_shape_refusal("value", "down", **ok) is None
    assert routed_fused.fused_routed_unit_shape_refusal("e4m3", "down", **{**ok, "cols": 64, "rates": (4,) * 64})
    assert routed_fused.fused_routed_unit_shape_refusal("value", "down", **{**ok, "rows": 192})
    for rates in ((3,) * 128, (3, 4) * 64):
        assert routed_fused.fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "rates": rates}) is None
    for rates in ((2, 4) * 64, (3, 4, 5, 4) * 32, (9,) * 128):
        assert routed_fused.fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "rates": rates})


def _stack_units(lane: str, experts: int, rows_of, rates_of, bits=WINDOW_BITS) -> dict:
    return {(group, part, expert): _unit(lane, rows_of(group), rates_of(group), bits)
            for group in MOE_GROUPS for part in MOE_GROUP_PROJECTIONS[group]
            for expert in range(experts)}


@pytest.mark.parametrize("anchor", ["reference", "runtime"])
@pytest.mark.parametrize("family", ["TESSERA_FP8", "TESSERA_BF16"])
@pytest.mark.parametrize("rows,rates", [(513, (1, 3, 5, 8)), (512, (4, 4, 4)), (19, (2, 7))])
def test_unit_pricing_is_the_axis_allocation(family, rows, rates, anchor):
    """The unit price plus retired input planes equals the preparation allocation."""
    experts = 3
    lane = FAMILY_OF[family]
    units = _stack_units(lane, experts, lambda _g: rows, lambda _g: rates)
    if anchor == "runtime":
        soa = _prepared_axes(lane, units, experts)
        actual = _distinct_storage_bytes([tensor for group in soa.values() for slot in group.values()
                                          for tensor in slot.values() if isinstance(tensor, torch.Tensor)])
    else:
        actual = _reference_bytes(lane, units, experts)
    per_unit = routed_window_unit_resident_bytes(
        family, rows, len(rates), rates, window_bits=WINDOW_BITS, tile_rows=TILE_ROWS)
    retired = 3 * _preparation_part_bytes(experts)
    for unit in units.values():
        grid = unit.table.numel() * 2 if lane == "value" else unit.codes_of_state.numel() + unit.native.numel()
        retired += unit.rep.runs.numel() * 4 + unit.rep.perm.numel() * 4 + grid + 3 * 4
    assert actual == 3 * experts * per_unit + retired
    assert per_unit != rows * len(rates) + rows * 4


def test_unit_pricing_refuses_what_the_lane_cannot_read():
    with pytest.raises(ValueError, match="window layout"):
        routed_window_unit_resident_bytes("TESSERA_FP8", 8, 2, (4, 4), window_bits=0, tile_rows=512)
    with pytest.raises(ValueError, match="geometry"):
        routed_window_unit_resident_bytes("TESSERA_FP8", 8, 3, (4, 4), window_bits=14, tile_rows=512)
    with pytest.raises(ValueError, match="family"):
        routed_window_unit_resident_bytes("unknown", 8, 2, (4, 4), window_bits=14, tile_rows=512)


def test_fused_shape_predicate_reads_the_manifest_alone():
    ok = dict(rows=128, cols=128, rates=(RATE_4,) * 128, window_bits=WINDOW_BITS)
    assert fused_routed_unit_shape_refusal("e4m3", "gate", **ok) is None
    assert fused_routed_unit_shape_refusal("value", "down", **ok) is None
    assert "columns" in fused_routed_unit_shape_refusal("e4m3", "down", **{**ok, "cols": 64, "rates": (RATE_4,) * 64})
    assert "window_bits" in fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "window_bits": 13})
    assert "hidden size" in fused_routed_unit_shape_refusal("value", "down", **{**ok, "rows": 192})
    assert "intermediate size" in fused_routed_unit_shape_refusal("value", "gate", **{**ok, "rows": 96})
    assert "column rates" in fused_routed_unit_shape_refusal("e4m3", "gate", **{**ok, "rates": (4,) * 96})
    # Contract v45 (tessera#694): one rate or two ADJACENT rates, in any
    # column order (the packer sorts them into runs).
    assert fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "rates": (3,) * 128}) is None
    assert fused_routed_unit_shape_refusal("e4m3", "gate", **{**ok, "rates": (3, 4) * 64}) is None
    assert fused_routed_unit_shape_refusal("value", "down", **{**ok, "rates": (5,) * 32 + (4,) * 96}) is None
    assert "not adjacent" in fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "rates": (2, 4) * 64})
    assert "3 runs" in fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "rates": (3, 4, 5, 4) * 32})
    assert "run table" in fused_routed_unit_shape_refusal("e4m3", "up", **{**ok, "rates": (9,) * 128})
    # The shared-memory inequality per launch, derived as the runtime derives
    # it: the two-table gate/up launch reaches the published routed set (every
    # rate since contract v49: rates 7 and 8 run at two word stages), the
    # one-table down launch every rate the kernel decodes.
    for rate in range(1, 9):
        uniform = {**ok, "rates": (rate,) * 128}
        for part in ("gate", "up"):
            refusal = fused_routed_unit_shape_refusal("e4m3", part, **uniform)
            assert (refusal is None) == (rate in routed_fused.ROUTED_LANE_RATES), (part, rate, refusal)
            if refusal is not None:
                assert "shared memory" in refusal
        assert fused_routed_unit_shape_refusal("e4m3", "down", **uniform) is None, rate



def test_fused_unit_pricing_is_the_lane_tables():
    """The explicit BF16 library owns the composed table and launch descriptors."""
    library = routed_fused.library_for("value")
    assert serving_parts.NATIVE_WINDOW_BITS == routed_fused.WINDOW_BITS
    assert serving_parts.ROUTED_FUSED_BLOCK_COLS == routed_fused.BK
    assert serving_parts.ROUTED_FUSED_BDESC_INTS == routed_fused.BDESC_INTS
    runs, _ok = routed_fused.run_pair(torch.tensor([[4, 0, 128, 0]], dtype=torch.int32), 128)
    assert runs.numel() == serving_parts.ROUTED_FUSED_RUN_PAIR_INTS
    assert routed_fused_unit_bytes(WINDOW_BITS, 128, table_element_bytes=1 if routed_fused.library_mma8(library) else 2) == 2 * (1 << WINDOW_BITS) + 4 * 8 + 4 * 12 * 4
    assert routed_fused_unit_bytes(WINDOW_BITS, 4096, table_element_bytes=1 if routed_fused.library_mma8(library) else 2) == 2 * (1 << WINDOW_BITS) + 32 + 48 * 128
    with pytest.raises(ValueError, match="column"):
        routed_fused_unit_bytes(WINDOW_BITS, 100, table_element_bytes=1 if routed_fused.library_mma8(library) else 2)


def test_dense_pricing_follows_the_dense_loaders_rate_bound():
    def role(rate, bits=WINDOW_BITS):
        return [{"rows": 256, "cols": 128, "rates": [rate] * 128, "window_bits": bits, "tile_rows": 512}]

    for kw in ({"native_library": "value"}, {"lane": "triton"}):
        priced = {rate: serving_parts.dense_resident_bytes_resident_mode(
            "TESSERA_BF16", 256, 128, native_roles=role(rate), **kw) for rate in (8, 9, 14)}
        assert priced[9] - priced[8] == 512 * 128 // 8
        assert priced[14] - priced[9] == 5 * 512 * 128 // 8
        for rate, bits in ((15, WINDOW_BITS), (15, 16), (9, 8)):
            with pytest.raises(ValueError, match="native dense window layout"):
                serving_parts.dense_resident_bytes_resident_mode(
                    "TESSERA_BF16", 256, 128, native_roles=role(rate, bits), **kw)


def _single_profile_stack_layouts(rates_w13, rates_w2) -> list:
    """The write loop's per-unit layout records for an ``EXPERTS``-deep stack."""
    layouts = []
    for group in MOE_GROUPS:
        for part in MOE_GROUP_PROJECTIONS[group]:
            rates = tuple(rates_w13 if group == "w13" else rates_w2)
            for expert in range(EXPERTS):
                layouts.append({"group": group, "projection": part, "expert": expert,
                                "rows": INTER if group == "w13" else HIDDEN, "cols": len(rates), "rates": rates,
                                "window_bits": WINDOW_BITS, "table_sha256": hashlib.sha256(b"one table").hexdigest()})
    return layouts


def test_a_mixed_rate_stack_is_priced_with_the_fused_lane_tables(monkeypatch):
    """Mixed and high-rate stacks retain selected tables. Native admission fails closed."""
    for family, rung in (("TESSERA_FP8", 896), ("TESSERA_BF16", 1792)):
        metadata = build_expert_metadata({"w13": [[rung, rung]] * EXPERTS, "w2": [[rung]] * EXPERTS})
        rates_w13 = bresenham_rate_schedule(root_from_q256(rung), HIDDEN, cap=8)
        rates_w2 = bresenham_rate_schedule(root_from_q256(rung), INTER, cap=8)
        layouts = _single_profile_stack_layouts(rates_w13, rates_w2)
        library = routed_fused.library_for(FAMILY_OF[family])
        priced = export.routed_stack_resident_bytes(
            family, EXPERTS, layouts, expert_classes=metadata["expert_classes"], native_library=library)
        table = (1 << WINDOW_BITS) * (1 if routed_fused.library_mma8(library) else 2)
        tables = sum(routed_fused_unit_bytes(WINDOW_BITS, layout["cols"], table_element_bytes=table >> WINDOW_BITS)
                     for layout in layouts) - (len(layouts) - 1) * table
        assert priced[1] == tables + 4 * EXPERTS
    record = {"family": family, "stack": STACK, "expert_classes": metadata["expert_classes"],
              "groups": {"w13": {"rows_each": INTER, "columns": HIDDEN},
                         "w2": {"rows_each": HIDDEN, "columns": INTER}}}
    export.check_native_class_geometry(record, fit_tp_size=FIT_TP)
    monkeypatch.setattr(routed_fused, "SM121_MAX_DYNAMIC_SMEM", 0)
    with pytest.raises(SystemExit, match="unservable_native_class_geometry.*shared memory"):
        export.check_native_class_geometry(record, fit_tp_size=FIT_TP)
    # A smaller device limit cannot silently demote the price to a compact lane.
    assert export.routed_stack_resident_bytes(
        family, EXPERTS, layouts, expert_classes=metadata["expert_classes"], native_library=library) == priced


@pytest.fixture(scope="module")
def trellis_solves():
    """``exported`` and ``exported_rdna`` request this memo, so one fixture component and one shard hold both."""
    return _identical_trellis_solves()


def _export(tmp_path_factory, request, solves, target, library):
    """Export real E4M3 wires for two experts with native-valid TP2 cuts."""
    base = tmp_path_factory.getbasetemp()
    out = (base.parent if hasattr(request.config, "workerinput") else base) / f"routed-pricing-{target}"
    tensors = moe_write._checkpoint(experts=EXPERTS, inter=INTER)
    config = moe_write._config()
    config["text_config"].update(n_routed_experts=EXPERTS, moe_intermediate_size=INTER, num_nextn_predict_layers=1)
    with out.with_suffix(".lock").open("a") as lock, pytest.MonkeyPatch.context() as monkeypatch:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not out.exists():
            # Exercise historical v88 repricing. The shared and distinct table cases below use v89.
            legacy_export(monkeypatch)
            monkeypatch.setattr(*solves)
            monkeypatch.delenv(routed_fused.ENV_E4M3_MMA, raising=False)
            monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
            moe_write._export(tmp_path_factory.mktemp("routed-pricing"), monkeypatch,
                              tensors, {STACK: {"grid": "E4M3", "q256": 1024}, **{
                                  f"model.language_model.layers.0.mlp.{p}.weight": "PASSTHROUGH"
                                  for p in ("gate_proj", "up_proj", "down_proj")}}, "--device", "cpu",
                              "--fit-tp-size", str(FIT_TP), *(["--target-platform", target] if target else []),
                              config=config).rename(out)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest.get("target_platform") == target
    assert manifest["modules"][STACK]["native_library"] == library
    groups = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
    assert next(g["scheme"] for g in groups.values() if STACK in g["targets"])["native_library"] == library
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        wires = {key: handle.get_tensor(key).numpy().tobytes()
                 for key in handle.keys() if key.startswith(STACK) and key.endswith(".wire")}
    return manifest, wires, tensors


@pytest.fixture(scope="module", params=[("sm_86", "e4m3"), ("sm_121", "e4m3mma")])
def exported(tmp_path_factory, request, trellis_solves):
    return _export(tmp_path_factory, request, trellis_solves, *request.param)


@pytest.fixture(scope="module")
def exported_rdna(tmp_path_factory, request, trellis_solves):
    return _export(tmp_path_factory, request, trellis_solves, "gfx1201", "e4m3mma")


def _served_rows(wires: dict) -> dict:
    """``(group, part, expert) -> `` the table bytes each wire serves, as the exporter keys them."""
    from tessera.unit_codec import served_table_row

    return {(group, part, expert): served_table_row(parse_compact_expert(
                wires[f"{STACK}.{expert}.{part}.wire"], device="cpu")[0].metadata)
            for group in MOE_GROUPS for part in MOE_GROUP_PROJECTIONS[group] for expert in range(EXPERTS)}


def _layouts(wires: dict) -> dict:
    """``(group, part, expert) -> (rows, cols, rates, window_bits)`` off the wires themselves."""
    layouts = {}
    for group in MOE_GROUPS:
        for part in MOE_GROUP_PROJECTIONS[group]:
            for expert in range(EXPERTS):
                (wire,) = parse_compact_expert(wires[f"{STACK}.{expert}.{part}.wire"], device="cpu")
                meta = wire.metadata
                layouts[(group, part, expert)] = (
                    meta.rows, meta.columns, tuple(meta.rates), int(meta.manifest.window_bits))
    return layouts


@pytest.mark.parametrize("anchor", ["reference", "runtime", "loader"])
def test_routed_stack_bytes_are_the_native_owner_allocation(exported, anchor, monkeypatch, native_cpu_control):
    """Verified wires set the retained TP1 allocation, including the selected
    native table.  ``loader``: the units come from the written wires through
    the serving loader (``prepare_window_compact``), so the manifest's price is
    tied to the owner the wires build, tables included (tessera#2560)."""
    manifest, wires, _tensors = exported
    record = manifest["modules"][STACK]
    assert record["family"] == "TESSERA_FP8"
    layouts, served = _layouts(wires), _served_rows(wires)
    units = {key: _unit("e4m3", rows, rates, bits, served[key]) for key, (rows, _c, rates, bits) in layouts.items()}
    metadata = {key: record[key] for key in ("expert_ids", "expert_classes")}
    library = record["native_library"]
    monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, "f16" if library == "e4m3" else "e4m3")
    if anchor == "loader":
        from tessera import kernel_wire
        from tessera.compact_prep import parse_compact_expert, prepare_window_compact

        # The word repack is a CUDA kernel; its CPU stand-in leaves the
        # destination (same allocation, same size) as allocated.  Residency
        # counts allocations, so every other plane and the table stay real.
        monkeypatch.setattr(kernel_wire, "window_repack_stream_cuda", lambda plane, *, out, **_kw: out)
        units = {(group, part, expert): prepare_window_compact(
                     parse_compact_expert(wires[f"{STACK}.{expert}.{part}.wire"], device="cpu")[0],
                     device="cpu", plan=kg.Plan())
                 for group, part, expert in layouts}
    if anchor == "reference":
        actual = _native_reference_bytes(units, EXPERTS, metadata, library)
    else:
        actual = _native_runtime_bytes("e4m3", units, EXPERTS, metadata, library)
    assert record["resident_bytes_resident_mode"] == actual
    for (group, part, _e), (rows, cols, rates, bits) in layouts.items():
        assert fused_routed_unit_shape_refusal(
            "e4m3", "down" if group == "w2" else part.removesuffix("_proj"),
            rows=rows, cols=cols, rates=rates, window_bits=bits) is None
    decoded_tile = sum(rows * cols + rows * 4 for rows, cols, _r, _b in layouts.values())
    assert record["resident_bytes_resident_mode"] != decoded_tile
    assert manifest["totals"]["resident_mode_bytes"] == sum(
        module["resident_bytes_resident_mode"] for module in manifest["modules"].values())


@pytest.mark.parametrize("anchor", ["reference", "runtime"])
def test_mtp_duplicate_is_its_own_line_item_and_the_total_is_the_sum(exported, anchor, monkeypatch, native_cpu_control):
    manifest, wires, tensors = exported
    record = manifest["modules"][STACK]
    metadata = {key: record[key] for key in ("expert_ids", "expert_classes")}
    library = record["native_library"]
    monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, "f16" if library == "e4m3" else "e4m3")
    block = manifest["totals"]["per_rank"]
    assert block["tp_size"] == FIT_TP and block["mtp_draft_layers"] == 1
    assert [row["rank"] for row in block["ranks"]] == list(range(FIT_TP))
    embed, head = tensors["model.embed_tokens.weight"], tensors["lm_head.weight"]
    duplicate = sum(vocab_parallel_rows(tensor.shape[0], FIT_TP) * tensor.shape[1] * tensor.element_size()
                    for tensor in (embed, head))
    assert duplicate > 0
    layouts, served = _layouts(wires), _served_rows(wires)
    for rank, row in enumerate(block["ranks"]):
        units = {}
        for key, (rows, cols, rates, bits) in layouts.items():
            if key[0] == "w13":
                units[key] = _unit("e4m3", rows // FIT_TP, rates, bits, served[key])
            else:
                local = cols // FIT_TP
                units[key] = _unit("e4m3", rows, rates[rank * local:(rank + 1) * local], bits, served[key])
        assert fused_routed_unit_shape_refusal(
            "e4m3", "down", rows=HIDDEN, cols=INTER // FIT_TP,
            rates=(RATE_4,) * (INTER // FIT_TP), window_bits=WINDOW_BITS) is None
        if anchor == "runtime":
            routed = _native_runtime_bytes("e4m3", units, EXPERTS, metadata, library)
        else:
            routed = _native_reference_bytes(units, EXPERTS, metadata, library)
        assert row["items"] == {"routed_moe_resident_mode_bytes": routed,
                                "dense_static_input_scale_bytes": 0,
                                "mtp_draft_embed_head_duplicate_bytes": duplicate}
        assert row["total_bytes"] == sum(row["items"].values())
        assert routed != record["resident_bytes_resident_mode"] // FIT_TP


def test_mtp_duplicate_remains_separate_and_total_is_the_sum():
    glm = [(154_880, 4096, 2), (154_880, 4096, 2)]
    assert serving_parts.mtp_draft_embed_head_duplicate_bytes(glm, 2) == 1_268_776_960
    assert serving_parts.mtp_draft_embed_head_duplicate_bytes(glm, 1) == 2 * 154_880 * 4096 * 2
    assert serving_parts.vocab_parallel_rows(100, 2) == 64
    block = serving_parts.per_rank_fit_items(tp_size=2, routed_bytes_by_rank=[10, 12],
                                            mtp_duplicate_bytes=0, mtp_layers=0)
    assert [r["items"]["mtp_draft_embed_head_duplicate_bytes"] for r in block["ranks"]] == [0, 0]
    assert [r["total_bytes"] for r in block["ranks"]] == [10, 12]
    assert all(r["total_bytes"] == sum(r["items"].values()) for r in block["ranks"])
    with pytest.raises(ValueError):
        serving_parts.per_rank_fit_items(tp_size=2, routed_bytes_by_rank=[10], mtp_duplicate_bytes=0, mtp_layers=0)


def test_glm_per_rank_pricing_matches_the_measured_load_bench():
    """Keep issue 624's historical preparation bytes distinct from current native retention.

    The old TP2 load retained raw grid, run, permutation and offset planes.
    Add those retired inputs to the current unit price to recover both measured figures.
    Native tables and inverse maps have separate owner proofs above.
    """
    experts, hidden, inter, tp = 288, 4096, 2048, 2

    def prepared_unit(family, rows, cols, rates):
        retained = routed_window_unit_resident_bytes(
            family, rows, cols, rates, window_bits=WINDOW_BITS, tile_rows=TILE_ROWS)
        raw_grid = (1 << WINDOW_BITS) * (2 if family == "TESSERA_BF16" else 1)
        if family == "TESSERA_FP8":
            raw_grid += 256
        return retained + raw_grid + 16 * len(set(rates)) + 4 * cols + 3 * 4

    def per_rank(family, rates_of):
        gate_up = 2 * prepared_unit(family, inter // tp, hidden, rates_of(hidden))
        down = prepared_unit(family, hidden, inter // tp, rates_of(inter // tp))
        return experts * (gate_up + down) + 3 * _preparation_part_bytes(experts)

    bf16 = per_rank("TESSERA_BF16", lambda cols: (4,) * cols)
    assert bf16 == 1_868_597_016
    fp8 = per_rank("TESSERA_FP8", lambda cols: (3, 4) * (cols // 2))
    assert fp8 == 1_628_183_832
    manifest_before = 7_257_194_496
    assert manifest_before // tp > 1.9 * bf16


#: q256 below 256 (rates 1 and 1/2, tessera#2906), off the 64 grid on step 16
#: (272, 416, 608), and the existing two-run and one-run rungs.
_E2M1_OWNER_Q256 = (128, 192, 272, 416, 448, 608, 896, 1024)


@pytest.mark.parametrize("rungs", [(q, q) for q in _E2M1_OWNER_Q256]
                         + [tuple(sorted((q, 640))) for q in _E2M1_OWNER_Q256]
                         + [(128, 272, 608, 1024)], ids=str)
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("tables", ["one", "per_expert"])
def test_e2m1_routed_owner_matches_exported_accounting(monkeypatch, rungs, tp_size, tables):
    """Priced == served for TESSERA_NVFP4 routed MoE: gs13 and gs2 (+8 B), no counter table.
    Several classes (tessera#2726) keep each expert's own rate and cut tail and add the int32
    storage inverse the route holds.  Every class's gate/up schedule is the per-code
    (E2M1x2, arity 2) root's, so a class below q256 256 loads (tessera#2906)."""
    from fractions import Fraction
    from tessera import routed_fused_e2m1 as fp4
    from tessera.compact_prep import WindowLutUnit
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.serving import nvfp4_moe_route

    hidden, inter, experts, class_count = 512, 512, len(rungs), len(set(rungs))
    classes = [{"start": s, "end": s + 1, "q256": {"w13": [q, q], "w2": [q]}} for s, q in enumerate(rungs)]
    if class_count == 1:
        classes = [{"start": 0, "end": experts, "q256": classes[0]["q256"]}]
    layouts = []
    cuts, codes = {}, {}
    for group, projections in MOE_GROUP_PROJECTIONS.items():
        rows, cols = (inter, hidden) if group == "w13" else (hidden, inter)
        for projection in projections:
            for expert in range(experts):
                rates = bresenham_rate_schedule(Fraction(rungs[expert], 128), cols, cap=8)
                codes[group, projection, expert] = _table_row("e2m1", tables, group, projection, expert)
                full = {"group": group, "projection": projection, "expert": expert, "rows": rows,
                        "cols": cols, "rates": rates, "window_bits": WINDOW_BITS,
                        "table_sha256": hashlib.sha256(codes[group, projection, expert].numpy().tobytes()).hexdigest()}
                layouts.append(full)
                cuts[group, projection, expert] = export.routed_unit_rank_cut(full, tp_size, 0)

    # The CUDA intake's layout: the last tile cut to whole items (tessera#2694).
    reps = {key: cut_tail(pack_bitstream(torch.zeros((cut["rows"] // 2, cut["cols"]), dtype=torch.int64),
                                         cut["rates"]), fp4.TAIL_TUPLES) for key, cut in cuts.items()}
    sizes = {group: {projection: [(reps[group, projection, e].words.numel(), reps[group, projection, e].runs.shape[0])
                                  for e in range(experts)] for projection in roles}
             for group, roles in MOE_GROUP_PROJECTIONS.items()}
    axes = {group: WindowUnitAxis(experts, roles, family="e2m1", word_runs=sizes[group] if class_count > 1 else None)
            for group, roles in MOE_GROUP_PROJECTIONS.items()}
    for (group, projection, expert), cut in cuts.items():
        rows, cols, rep = cut["rows"], cut["cols"], reps[group, projection, expert]
        unit = WindowLutUnit(
            rep=rep, codes=codes[group, projection, expert],
            scale_plane=torch.zeros(rows * cols // 32, dtype=torch.uint8),
            scale_lut=torch.zeros(16, dtype=torch.uint8), global_scale=1.0,
            window_bits=WINDOW_BITS, rows=rows, cols=cols, arity=2, half=16,
            initial_state=torch.zeros(cols, dtype=torch.int32), row_offset=0)
        axes[group].put(projection, expert, unit)

    bundles = nvfp4_moe_route._window_bundles(axes, experts, classes)
    # Only CUDA admission and native compiler loading are suppressed; the real
    # FusedRoutedE2M1MoE constructor builds the retained CPU tables and scales.
    monkeypatch.setattr(fp4, "fused_routed_e2m1_supported", lambda *_args: None)
    monkeypatch.setattr(fp4, "_ext", lambda: None)
    owner = fp4.FusedRoutedE2M1MoE.from_bundles(
        bundles.gate, bundles.up, bundles.down, expert_classes=classes, gs13=2.0, gs2=4.0)
    assert len(owner.classes) == class_count
    inverse = 4 * experts if class_count > 1 else 0   # the route's int32 storage inverse
    held = 1 if tables == "one" else experts      # gate, up and down read one [held, 2^14] tensor
    actual = _distinct_storage_bytes([tensor for _name, tensor in owner.named_tensors()])
    assert actual == owner.resident_bytes()
    assert not hasattr(owner, "counters")
    assert "routed_fused.counters" not in dict(owner.named_tables())

    priced = export.routed_stack_resident_bytes(
        "TESSERA_NVFP4", experts, layouts, expert_classes=classes, native_library=None,
        tp_size=tp_size, tp_rank=0)
    expected_tables = (
        3 * serving_parts.routed_window_part_resident_bytes(experts)
        + sum(routed_fused_unit_bytes(WINDOW_BITS, cut["cols"], family="TESSERA_NVFP4")
              for cut in cuts.values())
        + 8  # gs13 and gs2 static input scales only
        + held * (1 << WINDOW_BITS)  # the code tables, each held once
        + inverse
    )
    assert tuple(owner.gate.codes_all.shape) == (held, 1 << WINDOW_BITS)
    assert owner.gate.codes_all is owner.up.codes_all is owner.down.codes_all
    assert priced[1] == expected_tables
    assert sum(priced) == actual + inverse
    from tessera.metadata import NVFP4_T2
    scales = {t.untyped_storage().data_ptr()
              for t in (owner.gs13, owner.gs2, owner.ratio_gate, owner.ratio_up, owner.ratio_down)}
    weight_storage = _distinct_storage_bytes([
        tensor for _name, tensor in owner.named_tensors() if tensor.untyped_storage().data_ptr() not in scales])
    t2 = export.routed_stack_resident_bytes(
        "TESSERA_NVFP4", experts, layouts, expert_classes=classes, native_library=None,
        activation_contract=NVFP4_T2, tp_size=tp_size, tp_rank=0)
    assert t2[0] == priced[0]
    assert sum(t2) - inverse == weight_storage == actual - 4 * (2 + 3 * experts)


def test_a_manifest_priced_per_expert_table_is_repriced_from_its_wires(exported):
    """A manifest written before tessera#2560 charged one table per expert and
    projection.  ``reprice_routed_tables`` reads the written wires and gives
    back exactly what the exporter writes now, routed module, totals and
    every rank; a current manifest is its own fixed point."""
    import copy

    manifest, wires, _tensors = exported
    record = manifest["modules"][STACK]
    library = record["native_library"]
    assert export.reprice_routed_tables(manifest, wires.__getitem__) == manifest
    table = (1 << WINDOW_BITS) * (1 if routed_fused.library_mma8(library) else 2)
    held = 1                                      # every unit of this export serves one table
    stale = copy.deepcopy(manifest)
    extra = (len(record["roles"]) - held) * table
    stale["modules"][STACK]["resident_bytes_resident_mode"] += extra
    stale["totals"]["resident_mode_bytes"] += extra
    stale["totals"]["by_family"][record["family"]]["resident_mode_bytes"] += extra
    for row in stale["totals"]["per_rank"]["ranks"]:
        row["items"]["routed_moe_resident_mode_bytes"] += extra
        row["total_bytes"] += extra
    assert stale != manifest
    assert export.reprice_routed_tables(stale, wires.__getitem__) == manifest


def test_the_repricer_reads_each_role_as_the_serving_reader_does(exported):
    """A wire that is not the manifest's role (gate's container under up's
    name) is refused by the serving reader's own member check, and a routed
    module with no roles has nothing to price: both refuse by name."""
    import copy

    manifest, wires, _tensors = exported
    swapped = lambda name: wires[name.replace("up_proj", "gate_proj")]   # noqa: E731
    with pytest.raises(ValueError, match=r"holds roles \[\('gate_proj'.*declares \[\('up_proj'"):
        export.reprice_routed_tables(manifest, swapped)
    empty = copy.deepcopy(manifest)
    empty["modules"][STACK]["roles"] = []
    with pytest.raises(ValueError, match="no roles has no wires to price"):
        export.reprice_routed_tables(empty, wires.__getitem__)


def _stale(manifest, extra):
    """``manifest`` as written before tessera#2560: ``extra`` more routed bytes."""
    import copy

    stale = copy.deepcopy(manifest)
    record = stale["modules"][STACK]
    record["resident_bytes_resident_mode"] += extra
    stale["totals"]["resident_mode_bytes"] += extra
    stale["totals"]["by_family"][record["family"]]["resident_mode_bytes"] += extra
    for row in stale["totals"]["per_rank"]["ranks"]:
        row["items"]["routed_moe_resident_mode_bytes"] += extra
        row["total_bytes"] += extra
    pricing = stale.get("shared_candidate_resident_pricing")
    if pricing is not None:
        pricing["private_resident_bytes"][STACK] += extra
        pricing["resident_bytes"] += extra
    return stale


def test_the_repricer_moves_shared_candidate_prices(exported):
    """A repriced module's private price in ``shared_candidate_resident_pricing``
    moves with it, so the block's private plus shared composition still adds up.  The
    private price is the module's price less its shared groups (``build_pricing``); one
    that is not is refused, even when the block's total was moved to match it."""
    import copy

    from tessera import shared_candidate as sc

    manifest, wires, _tensors = exported
    components = [{"name": name, "shape": [4 if i == 0 else 2, 8], "dtype": "int64", "layout": "contiguous",
                   "bytes": (4 if i == 0 else 2) * 8 * 8} for i, name in enumerate(sc.COMPONENT_NAMES)]
    private = manifest["modules"][STACK]["resident_bytes_resident_mode"] - sum(c["bytes"] for c in components)
    priced = copy.deepcopy(manifest)
    priced["shared_candidate_resident_pricing"] = sc.validate_pricing({
        "schema": sc.PRICING_SCHEMA, "scope": "per_process_rank_device",
        "private_resident_bytes": {STACK: private},
        "groups": [{"group_id": "a" * 64, "members": [STACK], "components": components}],
        "resident_bytes": private + sum(c["bytes"] for c in components)})
    assert export.reprice_routed_tables(priced, wires.__getitem__) == priced
    assert export.reprice_routed_tables(_stale(priced, 12345), wires.__getitem__) == priced
    missing = copy.deepcopy(priced)
    missing["shared_candidate_resident_pricing"] = sc.validate_pricing({
        "schema": sc.PRICING_SCHEMA, "scope": "per_process_rank_device",
        "private_resident_bytes": {"other.module": private},
        "groups": [{"group_id": "a" * 64, "members": ["other.module"], "components": components}],
        "resident_bytes": private + sum(c["bytes"] for c in components)})
    with pytest.raises(ValueError, match="shared_candidate_resident_pricing.*missing"):
        export.reprice_routed_tables(missing, wires.__getitem__)
    skewed = copy.deepcopy(priced)
    skewed["shared_candidate_resident_pricing"]["private_resident_bytes"][STACK] += 1
    skewed["shared_candidate_resident_pricing"]["resident_bytes"] += 1
    sc.validate_pricing(skewed["shared_candidate_resident_pricing"])
    with pytest.raises(ValueError, match="private"):
        export.reprice_routed_tables(skewed, wires.__getitem__)


def test_the_repricer_refuses_a_wire_that_is_not_its_roles(exported_rdna):
    """Each role reads the wire of its own storage expert and projection.  A role pointed at
    another expert's wire of the same shape would price that expert's table twice and the
    other's not at all, so it is refused by name."""
    import copy

    manifest, wires, _tensors = exported_rdna
    roles = {(role["storage_expert"], role["role"]): role for role in manifest["modules"][STACK]["roles"]}
    for source, target in (((1, "up_proj"), (0, "up_proj")), ((1, "down_proj"), (1, "gate_proj"))):
        swapped = copy.deepcopy(manifest)
        moved = next(role for role in swapped["modules"][STACK]["roles"]
                     if (role["storage_expert"], role["role"]) == source)
        moved["wire"] = roles[target]["wire"]
        with pytest.raises(ValueError, match="must read its own wire"):
            export.reprice_routed_tables(swapped, wires.__getitem__)
    # A renamed tensor+wire pair under the same storage expert id must still match the declared projection.
    spoofed = copy.deepcopy(manifest)
    spoofed_wires = dict(wires)
    moved = next(role for role in spoofed["modules"][STACK]["roles"]
                 if (role["storage_expert"], role["role"]) == (1, "up_proj"))
    moved["tensor"] = f"{STACK}.1.review_extra.weight"
    moved["wire"] = f"{STACK}.1.review_extra.wire"
    spoofed_wires[moved["wire"]] = wires[roles[0, "up_proj"]["wire"]]
    with pytest.raises(ValueError, match="projection"):
        export.reprice_routed_tables(spoofed, spoofed_wires.__getitem__)
    # Legitimate shard aliases (e.g. w3 -> up_proj) remain accepted.
    aliased = copy.deepcopy(manifest)
    aliased_wires = dict(wires)
    moved_alias = next(role for role in aliased["modules"][STACK]["roles"]
                       if (role["storage_expert"], role["role"]) == (1, "up_proj"))
    orig_wire = moved_alias["wire"]
    moved_alias["tensor"] = f"{STACK}.1.w3.weight"
    moved_alias["wire"] = f"{STACK}.1.w3.wire"
    aliased_wires[moved_alias["wire"]] = wires[orig_wire]
    assert export.reprice_routed_tables(aliased, aliased_wires.__getitem__)["modules"][STACK][
        "resident_bytes_resident_mode"
    ] == manifest["modules"][STACK]["resident_bytes_resident_mode"]

    # P1 #4: substituting a sibling expert's wire bytes under expert 0's wire key must be refused.
    sibling_bytes = dict(wires)
    sibling_bytes[roles[0, "down_proj"]["wire"]] = wires[roles[1, "down_proj"]["wire"]]
    with pytest.raises(ValueError, match="global expert 0's down_proj"):
        export.reprice_routed_tables(manifest, sibling_bytes.__getitem__)


def test_the_repricer_refuses_a_library_or_contract_it_cannot_price(exported_rdna):
    """An invalid ``native_library`` or ``activation_contract`` (including explicit ``null``)
    is refused rather than written back, while a legacy omitted ``activation_contract``
    resolves through the canonical validator."""
    import copy

    manifest, wires, _tensors = exported_rdna
    for field in ("native_library", "activation_contract"):
        broken = copy.deepcopy(manifest)
        broken["modules"][STACK][field] = "invalid"
        with pytest.raises(ValueError, match=field):
            export.reprice_routed_tables(broken, wires.__getitem__)
    null_contract = copy.deepcopy(manifest)
    null_contract["modules"][STACK]["activation_contract"] = None
    with pytest.raises(ValueError, match="activation_contract"):
        export.reprice_routed_tables(null_contract, wires.__getitem__)
    omitted_contract = copy.deepcopy(manifest)
    omitted_contract["modules"][STACK].pop("activation_contract")
    repriced = export.reprice_routed_tables(omitted_contract, wires.__getitem__)
    assert (repriced["modules"][STACK]["resident_bytes_resident_mode"]
            == manifest["modules"][STACK]["resident_bytes_resident_mode"])


def test_the_repricer_refuses_a_rank_roster_it_cannot_price(exported_rdna):
    """A ``tp_size`` that is not a positive integer, and per-rank rows that do not price
    ranks ``0 .. tp_size - 1`` exactly once, are refused rather than written back."""
    import copy

    manifest, wires, _tensors = exported_rdna
    ranks = manifest["totals"]["per_rank"]["ranks"]
    for tp_size, rows in ((2, []), (2, [ranks[0], ranks[0]]), (2, ranks[:1]), (1, ranks), (0, ranks),
                          ("2", ranks), (2, [dict(ranks[0]), dict(ranks[1], rank=2)])):
        broken = copy.deepcopy(manifest)
        broken["totals"]["per_rank"].update(tp_size=tp_size, ranks=copy.deepcopy(rows))
        with pytest.raises(ValueError, match="rank"):
            export.reprice_routed_tables(broken, wires.__getitem__)


def test_an_rdna_manifest_is_priced_by_the_tables_its_owner_holds(exported_rdna, monkeypatch):
    """A gfx1201 export prices the routed stack by the tables the RDNA owner holds: the
    wires' units build an owner that holds one E4M3 table for every expert and projection,
    and its bytes plus the inverse map are the manifest's price.  A manifest written before
    the RDNA lane shared tables (one table per expert and projection) is repriced to the
    current one, which is its own fixed point."""
    from tessera import kernel_wire
    from tessera.compact_prep import prepare_window_compact
    from tessera.serving import rdna_target, rdna_window_dispatch

    manifest, wires, _tensors = exported_rdna
    record = manifest["modules"][STACK]
    # The word repack is a CUDA kernel; its CPU stand-in leaves the words as allocated.
    # Residency counts allocations, and the tables come from the wires.
    monkeypatch.setattr(kernel_wire, "window_repack_stream_cuda", lambda plane, *, out, **_kw: out)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, context="": "gfx1201")
    units = [[prepare_window_compact(parse_compact_expert(wires[f"{STACK}.{e}.{part}.wire"], device="cpu")[0],
                                     device="cpu", plan=kg.Plan()) for e in range(EXPERTS)]
             for part in ("gate_proj", "up_proj", "down_proj")]
    owner = rdna_window_dispatch.prepare_rdna_window_moe_from_units(*units, family="e4m3", device="cpu",
                                                                    warm=lambda *_: None)
    assert tuple(owner.w13.tables.shape) == (1, 1, 1 << WINDOW_BITS) and owner.w2.tables is owner.w13.tables
    assert record["resident_bytes_resident_mode"] == owner.resident_bytes() + 4 * EXPERTS
    assert export.reprice_routed_tables(manifest, wires.__getitem__) == manifest
    stale = _stale(manifest, (len(record["roles"]) - 1) * (1 << WINDOW_BITS))
    assert stale != manifest
    assert export.reprice_routed_tables(stale, wires.__getitem__) == manifest


def test_the_repricer_refuses_mismatched_wire_scheme_and_role_group(exported, monkeypatch):
    """A same-shape wire from another grid/family (E2M1x2 under an FP8 role)
    and a role stamped with the wrong cut group are refused by name."""
    import copy

    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.export import encode_linear_planes
    from tessera.fused import pack_fused
    from tessera.manifest import BodyKind, ScalePlaneKind

    monkeypatch.setattr(*_identical_trellis_solves())
    manifest, wires, tensors = exported
    record = manifest["modules"][STACK]
    gate_role = next(r for r in record["roles"] if r["role"] == "gate_proj")
    e2m1_exported, _, _ = encode_linear_planes(
        tensors[gate_role["tensor"]].float().contiguous(), grid=tuple_grid(E2M1_GRID, 2),
        q256=896, body=BodyKind.WINDOW, scale_plane=ScalePlaneKind.LUT, window_bits=WINDOW_BITS,
        scale_refit=0, verify=False)
    e2m1_blob = pack_fused([(gate_role["role"], e2m1_exported.rows, e2m1_exported.blob)])
    wrong_wire = dict(wires)
    wrong_wire[gate_role["wire"]] = e2m1_blob
    with pytest.raises(ValueError, match="E2M1x2"):
        export.reprice_routed_tables(manifest, wrong_wire.__getitem__)
    wrong_group = copy.deepcopy(manifest)
    next(r for r in wrong_group["modules"][STACK]["roles"] if r["role"] == "gate_proj")["group"] = "w2"
    with pytest.raises(ValueError, match="belongs to group 'w13', not 'w2'"):
        export.reprice_routed_tables(wrong_group, wires.__getitem__)
    short_stride = copy.deepcopy(manifest)
    short_stride["modules"][STACK]["wire_stride"]["w13"] = len(wires[gate_role["wire"]]) - 1
    with pytest.raises(ValueError, match="wire_stride"):
        export.reprice_routed_tables(short_stride, wires.__getitem__)
    mismatched_schedule = copy.deepcopy(manifest)
    mismatched_schedule["modules"][STACK]["expert_classes"][0]["q256"]["w13"] = [768, 1024]
    schedule_wires = dict(wires)
    for role in mismatched_schedule["modules"][STACK]["roles"]:
        if role["role"] == "gate_proj":
            role["q256"] = 768
            exp_768, _, _ = encode_linear_planes(
                tensors[role["tensor"]].float().contiguous(), grid=export.grid_for("E4M3"),
                q256=768, body=BodyKind.WINDOW, scale_plane=ScalePlaneKind.CHANNEL, window_bits=WINDOW_BITS,
                scale_refit=0, verify=False)
            schedule_wires[role["wire"]] = pack_fused([(role["role"], exp_768.rows, exp_768.blob)])
    with pytest.raises(ValueError, match="unservable_gate_up_schedule"):
        export.reprice_routed_tables(mismatched_schedule, schedule_wires.__getitem__)


def _export_two_experts(tmp_path, monkeypatch, grid, q256, target, hidden, inter, tables):
    """Export two experts' real wires; ``distinct`` gives each expert's up its own window seed."""
    experts = 2
    monkeypatch.setattr(moe_write, "HIDDEN", hidden)
    tensors = moe_write._checkpoint(experts=experts, inter=inter)
    config = moe_write._config()
    config["text_config"].update(hidden_size=hidden, moe_intermediate_size=inter, n_routed_experts=experts)
    orig_encode = export.encode_linear_planes

    def encode_with_tables(*args, **kwargs):
        kw = dict(kwargs, scale_refit=0)
        name = kw.get("name", "")
        if tables == "distinct" and name.startswith(STACK + ".") and name.endswith(".up_proj.weight"):
            expert_idx = int(name.split(".")[-3])
            kw["window_seed"] = 101 + expert_idx
        return orig_encode(*args, **kw)

    monkeypatch.setattr(export, "encode_linear_planes", encode_with_tables)
    monkeypatch.setattr(*_identical_trellis_solves())
    monkeypatch.delenv(routed_fused.ENV_E4M3_MMA, raising=False)
    plan = {k: "PASSTHROUGH" for k in tensors
            if k.endswith(".weight") and not k.startswith(STACK + ".")
            and k not in ("lm_head.weight", "model.embed_tokens.weight", f"{moe_write.LAYER}.mlp.gate.weight")}
    plan[STACK] = {"grid": grid, "q256": q256}
    extra = ["--device", "cpu", "--fit-tp-size", "1", "--allow-unserveable", "--target-platform", target]
    if grid == "E2M1x2":
        scales_path = tmp_path / "scales.safetensors"
        scales = {f"{STACK}.{e}.{p}.input_global_scale": torch.tensor(2.0, dtype=torch.float32)
                  for e in range(experts) for p in ("gate_proj", "up_proj", "down_proj")}
        safetensors_torch.save_file(scales, str(scales_path))
        extra.extend(["--input-scales", str(scales_path)])
    out = moe_write._export(tmp_path, monkeypatch, tensors, plan, *extra, config=config)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    record = manifest["modules"][STACK]
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        wires = {key: handle.get_tensor(key).numpy().tobytes()
                 for key in handle.keys() if key.startswith(STACK) and key.endswith(".wire")}
    from tessera.shared_alphabet import checkpoint_tables
    shared = checkpoint_tables(out)
    parsed = {(role["group"], role["role"], role["storage_expert"]): parse_compact_expert(
                  wires[role["wire"]], device="cpu", shared_tables=shared)[0]
              for role in record["roles"]}
    return manifest, record, wires, parsed, shared


def _one_shard(*rows):
    """Rows with the same grid, q256, hidden and inter export the same weights: one shard group shares their solves."""
    return [pytest.param(*r, marks=pytest.mark.xdist_group(name="two-experts-{}-{}-{}x{}".format(*r[:2], *r[-2:]))) for r in rows]


@pytest.mark.parametrize("grid,q256,target,library,element_bytes,hidden,inter", _one_shard(
    ("BF16", 1024, "sm_121", "value", 2, 128, 128),
    ("E4M3", 1024, "sm_86", "e4m3", 2, 128, 128),
    ("E4M3", 1024, "sm_121", "e4m3mma", 1, 128, 128),
    ("E2M1x2", 896, "sm_121", "e2m1", 1, 256, 256),
))
@pytest.mark.parametrize("tables", ["shared", "distinct"])
def test_written_wires_match_native_owner_across_all_libraries_shared_and_distinct(
        tmp_path, monkeypatch, native_cpu_control, grid, q256, target, library, element_bytes, hidden, inter, tables):
    """Priced == written == served for all four CUDA routed libraries on real
    exported wires, with both one shared table and heterogeneous per-expert
    tables (gate/down shared [1, 2^14], up distinct [2, 2^14])."""
    from tessera import kernel_wire, routed_fused_e2m1 as fp4
    from tessera.compact_prep import prepare_window_compact, prepare_window_lut_compact
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.serving import nvfp4_moe_route
    from tessera.unit_codec import served_table_sha256

    experts = 2
    manifest, record, wires, parsed, sidecar = _export_two_experts(tmp_path, monkeypatch, grid, q256, target, hidden, inter,
                                                          tables)
    digests = {served_table_sha256(wire.metadata) for wire in parsed.values()}
    assert len(digests) == (1 if tables == "shared" else 3)

    monkeypatch.setattr(kernel_wire, "window_repack_stream_cuda", lambda plane, *, out, **_kw: out)
    if library == "e2m1":
        axes = {group: WindowUnitAxis(experts, roles, family="e2m1")
                for group, roles in MOE_GROUP_PROJECTIONS.items()}
        for (group, part, expert), wire in parsed.items():
            axes[group].put(part, expert, prepare_window_lut_compact(wire, device="cpu", tail=fp4.TAIL_TUPLES))
        bundles = nvfp4_moe_route._window_bundles(axes, experts, record["expert_classes"])
        monkeypatch.setattr(fp4, "fused_routed_e2m1_supported", lambda *_args: None)
        monkeypatch.setattr(fp4, "_ext", lambda: None)
        owner = fp4.FusedRoutedE2M1MoE.from_bundles(bundles.gate, bundles.up, bundles.down, gs13=2.0, gs2=2.0)
        held = (owner.gate.codes_all, owner.up.codes_all, owner.down.codes_all)
        actual = _distinct_storage_bytes([tensor for _name, tensor in owner.named_tensors()])
        assert actual == owner.resident_bytes()
    else:
        lane = FAMILY_OF[record["family"]]
        assert record["native_library"] == library
        monkeypatch.setenv(routed_fused.ENV_E4M3_MMA, "f16" if library == "e4m3" else "e4m3")
        units = {key: prepare_window_compact(wire, device="cpu", plan=kg.Plan()) for key, wire in parsed.items()}
        packed = _prepared_stack(lane, units, experts, record["expert_classes"])
        adapter = packed.adapter()
        assert adapter.library == library
        held = (adapter.table_gate, adapter.table_up, adapter.table_down)
        inverse = torch.tensor(inverse_expert_ids(record["expert_ids"]), dtype=torch.int32)
        actual = _distinct_storage_bytes([tensor for _name, tensor in packed.native_owner().named_tensors()] + [inverse])
    assert all(t.element_size() == element_bytes for t in held)
    if tables == "shared":
        assert tuple(int(t.shape[0]) for t in held) == (1, 1, 1)
        assert held[0] is held[1] is held[2]
    else:
        assert tuple(int(t.shape[0]) for t in held) == (1, 2, 1)
        assert held[0] is held[2] and held[1] is not held[0] and held[1].data_ptr() != held[0].data_ptr()
    assert record["resident_bytes_resident_mode"] == actual
    assert export.reprice_routed_tables(manifest, wires.__getitem__, shared_tables=sidecar) == manifest


@pytest.mark.parametrize("grid,q256,family,hidden,inter", _one_shard(
    ("BF16", 1024, "value", 128, 128),
    ("E4M3", 1024, "e4m3", 128, 128),
    ("E2M1x2", 896, "e2m1", 256, 256),
))
@pytest.mark.parametrize("tables", ["shared", "distinct"])
def test_written_wires_match_the_rdna_owner_shared_and_distinct(tmp_path, monkeypatch, grid, q256, family, hidden,
                                                                inter, tables):
    """Priced == written == served for the three RDNA routed families on real gfx1201 wires.
    One shared table: one [1, 1, 2^14] bank that w2 reads.  Each expert's up on its own window
    seed: w13 holds [2, 2, 2^14] and w2 its own [1, 1, 2^14]."""
    from tessera import kernel_wire
    from tessera.compact_prep import prepare_window_compact, prepare_window_lut_compact
    from tessera.serving import rdna_a4_dispatch, rdna_target, rdna_window_dispatch

    experts = 2
    manifest, record, wires, parsed, sidecar = _export_two_experts(tmp_path, monkeypatch, grid, q256, "gfx1201", hidden, inter,
                                                          tables)
    monkeypatch.setattr(kernel_wire, "window_repack_stream_cuda", lambda plane, *, out, **_kw: out)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda device, context="": "gfx1201")
    prepare = (prepare_window_lut_compact if family == "e2m1"
               else partial(prepare_window_compact, plan=kg.Plan()))
    units = [[prepare(parsed["w2" if part == "down_proj" else "w13", part, e], device="cpu") for e in range(experts)]
             for part in ("gate_proj", "up_proj", "down_proj")]
    if family == "e2m1":
        owner = rdna_a4_dispatch.prepare_rdna_a4_moe_from_units(*units, device="cpu", gs13=2.0, gs2=2.0,
                                                                warm=lambda *_: None)
    else:
        owner = rdna_window_dispatch.prepare_rdna_window_moe_from_units(*units, family=family, device="cpu",
                                                                        warm=lambda *_: None)
    shared = tables == "shared"
    assert tuple(owner.w13.tables.shape) == ((1, 1) if shared else (2, 2)) + (1 << WINDOW_BITS,)
    assert tuple(owner.w2.tables.shape) == (1, 1, 1 << WINDOW_BITS)
    assert (owner.w2.tables is owner.w13.tables) == shared
    assert record["resident_bytes_resident_mode"] == owner.resident_bytes() + (0 if family == "e2m1" else 4 * experts)
    assert export.reprice_routed_tables(manifest, wires.__getitem__, shared_tables=sidecar) == manifest


@pytest.mark.parametrize("text, layers", [
    ({"mtp_num_hidden_layers": 1, "num_hidden_layers": 40}, 1),     # Qwen4
    ({"num_nextn_predict_layers": 1}, 1),                           # GLM
    ({"num_hidden_layers": 40}, 0),                                 # no draft
    ({"mtp_num_hidden_layers": 0, "num_nextn_predict_layers": 1}, 0),  # an explicit 0 is Qwen4's answer
])
def test_the_mtp_draft_depth_is_read_under_either_architectures_name(text, layers):
    """tessera#2747: reading only GLM's num_nextn_predict_layers priced no Qwen4 draft."""
    assert serving_parts.mtp_draft_layers({"text_config": text}) == layers
    assert serving_parts.mtp_draft_layers(text) == layers


@pytest.mark.parametrize("config, priced", [
    ({"architectures": ["Qwen4MoeForConditionalGeneration"],
      "text_config": {"mtp_num_hidden_layers": 1}}, False),        # stock draft shares both
    ({"architectures": ["Glm5NextForConditionalGeneration"],
      "text_config": {"num_nextn_predict_layers": 1}}, True),      # #645 allowance stays
    ({"architectures": ["Qwen4MoeForConditionalGeneration"],
      "text_config": {"num_hidden_layers": 40}}, False),           # no draft
])
def test_the_vocabulary_duplicate_is_priced_only_where_the_draft_holds_one(config, priced):
    """tessera#2747: the Qwen4 stock draft binds the target's embed_tokens and lm_head."""
    assert serving_parts.mtp_draft_duplicates_vocabulary(config) is priced
    # Astra R1 P1-6 on #2770: the 0 is scoped, in the artifact, to the default speculative config.
    note = serving_parts.per_rank_fit_items(tp_size=1, routed_bytes_by_rank=[0], mtp_duplicate_bytes=0,
                                            mtp_layers=1)["note"]
    assert "draft_lm_head_quantization" in note


def test_a_merge_accepts_a_pre_2747_qwen4_part_and_refuses_disagreeing_parts():
    """Astra R1 P1-1 on #2770: an older exporter's Qwen4 part records 0 draft layers."""
    qwen4 = {"architectures": ["Qwen4MoeForConditionalGeneration"],
             "text_config": {"mtp_num_hidden_layers": 1}}
    assert serving_parts.merged_mtp_draft_layers(qwen4, [0, 0]) == 0      # the old writer
    assert serving_parts.merged_mtp_draft_layers(qwen4, [1, 1]) == 1      # today's writer
    for recorded in ([0, 1], [2, 2]):
        with pytest.raises(ValueError, match="MTP draft depths"):
            serving_parts.merged_mtp_draft_layers(qwen4, recorded)
    glm = {"text_config": {"num_nextn_predict_layers": 1}}
    assert serving_parts.merged_mtp_draft_layers(glm, [1]) == 1
    with pytest.raises(ValueError, match="MTP draft depths"):
        serving_parts.merged_mtp_draft_layers(glm, [0])


def test_mx_t2_price():
    layouts = [dict(expert=0, group=group, projection=p, rows=256, cols=256, window_bits=14, rates=(4,) * 256)
               for group, names in MOE_GROUP_PROJECTIONS.items() for p in names]
    cls = dict(start=0, end=1, q256={"w13": [1024, 1024], "w2": [1024]})
    price = partial(export.routed_stack_resident_bytes, "TESSERA_FP8", 1, layouts,
                    expert_classes=[cls], native_library="tessera_regdirect_routed", activation_contract=export.FP8_T2)
    channel, overhead = price()
    cls["scale_group_k"] = {"w13": [128, 128], "w2": [256]}
    for layout in layouts:
        layout["scale_group_k"] = cls["scale_group_k"][layout["group"]][0]
    assert price() == (channel - 3 * 256 * 4 + 256 * (2 + 2 + 1), overhead)
    layouts[0]["scale_group_k"] = 32
    with pytest.raises(ValueError, match="scale_group_k"):
        price()
