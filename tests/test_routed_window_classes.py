"""Class-local storage and device-prefix controls; CUDA parity lives separately."""
import dataclasses
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tessera import routed_fused as rf
from tessera.errors import GrammarError
from tessera.native_window_moe import PackedWindowMoeBundles
from tessera.window_gemm_grouped import PreparedGroupedWindowGemm
from routed_window_classes_support import allow_cpu, descriptors, projection


def test_mixed_flat_storage_constructs_without_padding(monkeypatch):
    allow_cpu(monkeypatch)
    roles = [projection() for _ in range(3)]
    # The old whole-stack lane cannot view this exact, unequal-stride storage.
    with pytest.raises(GrammarError, match="equal parts|uniform"):
        rf.words_by_expert(roles[0])
    adapter = rf.FusedRoutedWindowMoE.from_bundles(*roles, expert_classes=descriptors())
    assert len(adapter.classes) == 2
    for index, cls in enumerate(adapter.classes):
        for role, original in zip((cls.gate, cls.up, cls.down), roles):
            assert role.experts == 2
            assert role.words_all.untyped_storage().data_ptr() == original.words_all.untyped_storage().data_ptr()
            assert role.words_all.numel() == sum(original.total_words[2*index:2*index+2].tolist())
            assert role.init_all.untyped_storage().data_ptr() == original.init_all.untyped_storage().data_ptr()
            assert role.scale_all.untyped_storage().data_ptr() == original.scale_all.untyped_storage().data_ptr()


def test_class_views_bound_every_plane_and_normalize_offsets():
    original = projection()
    view = rf.grouped_class_view(original, 2, 4)
    assert view.experts == 2
    assert view.words_all.shape == (2, 16 * 4 * 128)
    assert torch.equal(view.words_all.reshape(-1), original.words_all[original.word_off[2]:])
    assert view.word_off.tolist() == [0, 16 * 4 * 128]
    assert view.run_off.tolist() == [0, 1, 2]
    for field in ("words_all", "table_all", "runs_all", "scale_all", "init_all", "has_init", "perm_all"):
        a, b = getattr(original, field), getattr(view, field)
        assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr(), field
    assert torch.equal(view.runs_all, original.runs_all[2:4])


@pytest.mark.parametrize("field", ["table_all", "codes_all"])
def test_class_view_keeps_a_one_row_table_that_every_expert_reads(field):
    """A ``[1, 2^L]`` table is every expert's row (``shared_tables``, tessera#2560), so a
    class view past expert 0 keeps it whole rather than slicing it empty."""
    original = projection()
    row = torch.arange(rf.TABLE_ENTRIES, dtype=torch.int32).to(torch.uint8)[None]
    view = rf.grouped_class_view(dataclasses.replace(original, **{field: row}), 2, 4)
    assert getattr(view, field) is row


@pytest.mark.parametrize("start,end", [(-1, 2), (0, 5), (2, 2), (3, 1), (True, 2)])
def test_class_view_refuses_outside_or_empty_extent(start, end):
    with pytest.raises(GrammarError, match="class extent"):
        rf.grouped_class_view(projection(), start, end)


def test_class_view_refuses_unequal_or_overlapping_word_extents():
    with pytest.raises(GrammarError, match="stride|word"):
        rf.grouped_class_view(projection(), 0, 4)
    role = projection()
    bad = role.word_off.clone()
    bad[2] -= 1
    with pytest.raises(GrammarError, match="word"):
        rf.grouped_class_view(dataclasses.replace(role, word_off=bad), 2, 4)


def test_required_class_metadata_has_no_identity_fallback():
    with pytest.raises(TypeError, match="expert_classes"):
        PackedWindowMoeBundles(*[projection() for _ in range(3)], family="value")


def test_declared_profile_must_match_stored_schedule(monkeypatch):
    allow_cpu(monkeypatch)
    bad = descriptors(((0, 2, 512), (2, 4, 1024)))
    with pytest.raises(GrammarError, match="q256|schedule"):
        rf.FusedRoutedWindowMoE.from_bundles(*[projection() for _ in range(3)], expert_classes=bad)


def test_counter_start_reads_current_device_prefix_without_rebasing_routes():
    counter = torch.empty(1, dtype=torch.int32)
    prefix = torch.tensor([0, 2, 3, 5, 5], dtype=torch.int32)
    from tessera.routed_class_dispatch import initialize_class_counter
    initialize_class_counter(counter, prefix, 2, 9)
    assert counter.tolist() == [27]
    prefix[2] = 7
    initialize_class_counter(counter, prefix, 2, 9)
    assert counter.tolist() == [63]


def test_metadata_and_native_aliases_are_charged_once(monkeypatch):
    allow_cpu(monkeypatch)
    packed = PackedWindowMoeBundles(*[projection() for _ in range(3)], family="value",
                                   expert_classes=descriptors())
    adapter = packed.adapter()
    owner = packed.native_owner()
    assert owner.adapter() is adapter
    # Count the native planes directly from this fixture geometry. The raw
    # runs, offsets, permutations, codes, and native tables do not survive.
    experts, rows, cols = 4, 128, 128
    words = (2 * (16 * 3 * cols) + 2 * (16 * 4 * cols)) * 4
    # Gate, up and down serve one zero table: one [1, 2^14] bf16 tensor (tessera#2560).
    table = (1 << 14) * 2
    scales = experts * rows * 4
    init = experts * cols * 4
    has_init = experts * 4
    pairs = experts * 8 * 4
    descriptors_bytes = experts * (cols // 32) * 12 * 4
    assert owner.resident_bytes() == 3 * (words + scales + init + has_init + pairs + descriptors_bytes) + table
    # Each invocation takes private counters, so the adapter retains none (tessera#2587).
    assert not hasattr(adapter, "counters")
    assert not any("counters" in name for name, _ in owner.named_tensors())
    for cls in adapter.classes:
        assert cls.table_gate.untyped_storage().data_ptr() == owner.gate.table_all.untyped_storage().data_ptr()


def test_factory_does_not_substitute_compact_on_native_failure(monkeypatch):
    allow_cpu(monkeypatch)
    packed = PackedWindowMoeBundles(*[projection() for _ in range(3)], family="value",
                                   expert_classes=descriptors())
    monkeypatch.setattr(rf, "_ext", lambda library: (_ for _ in ()).throw(RuntimeError("no toolchain")))
    with pytest.raises(RuntimeError, match="no toolchain"):
        packed.adapter()
    assert "_adapter" not in packed.__dict__


@pytest.mark.parametrize("reverse", [False, True])
def test_classes_launch_on_caller_stream_in_issue_order(monkeypatch, reverse):
    from tessera.routed_class_dispatch import dispatch_class_projection
    allow_cpu(monkeypatch)
    # tessera#2693: side streams queued behind each layer slowed GB10 caller-stream kernels.
    def no_side_stream(*args, **kwargs):
        raise AssertionError("class dispatch must not create, enter or record a side stream")
    for name in ("Stream", "Event", "stream"):
        monkeypatch.setattr(torch.cuda, name, no_side_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", no_side_stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(rf, "_sm_count", lambda index: 132)
    launches = []
    class Library:
        def routed_fused_forward(self, *args):
            launches.append((args[25].clone(), args[22], args[21].clone(), args[-2], args[3]))
    monkeypatch.setattr(rf, "_ext", lambda library: Library())
    adapter = rf.FusedRoutedWindowMoE.from_bundles(*[projection() for _ in range(3)],
        expert_classes=descriptors())
    resources = adapter.dispatch_resources
    assert resources.empty.numel() == 0
    ids = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
    rw = torch.ones_like(ids, dtype=torch.float32)
    routing = rf._routing_tables(ids, rw, 4, torch.device("cpu"), (rf.BM,))
    out = torch.empty(4, 128, dtype=torch.bfloat16)
    x = torch.empty(2, 128, dtype=torch.bfloat16)
    order = (1, 0) if reverse else (0, 1)
    counters = torch.empty((len(adapter.classes), 2), dtype=torch.int32)
    monkeypatch.setattr(torch, "empty", no_side_stream)
    for prefix in ([0, 2, 3, 5, 5], [0, 0, 0, 1, 3], [0, 1, 6, 7, 8]):
        routing.superblocks(rf.BM).copy_(torch.tensor(prefix, dtype=torch.int32))
        counters.fill_(-99)
        for mode, n_blocks in ((0, 2), (2, 1)):
            dispatch_class_projection(mode, x if mode == 0 else out, None, routing,
                parameters=adapter.operands, starts=adapter.operands["starts"],
                ends=adapter.operands["ends"], issue_order=order, counters=counters,
                resources=resources, mul_weight=False, limit=float("inf"),
                a_row_mode=0 if mode == 0 else 1, out=out)
            for launch, c in zip(launches[-2:], order, strict=True):
                counter, index, offsets, grid, empty = launch
                assert offsets.tolist() == routing.offsets[2*c:2*c+3].tolist()
                assert counter.tolist() == [prefix[2*c] * n_blocks]
                assert index is routing.flat_sorted
                assert grid == 132
                assert empty is resources.empty
    assert len(launches) == 3 * 2 * len(order)


def test_dispatch_resources_have_one_adapter_owner(monkeypatch):
    import gc
    import weakref
    allow_cpu(monkeypatch)
    adapters = [rf.FusedRoutedWindowMoE.from_bundles(*[projection() for _ in range(3)],
                expert_classes=descriptors()) for _ in range(2)]
    first, second = adapters
    assert first.dispatch_resources is not second.dispatch_resources
    assert first.dispatch_resources.empty is not second.dispatch_resources.empty
    key = first.resource_key
    assert rf.resolve_dispatch_resources(key) is first.dispatch_resources
    ref = weakref.ref(first.dispatch_resources)
    del first, adapters
    gc.collect()
    assert ref() is None
    with pytest.raises(GrammarError, match="owner no longer exists"):
        rf.resolve_dispatch_resources(key)
    assert rf.resolve_dispatch_resources(second.resource_key) is second.dispatch_resources



def test_bound_kernel_widths_recompute_from_one_route_population(monkeypatch):
    allow_cpu(monkeypatch)
    adapter = rf.FusedRoutedWindowMoE.from_bundles(*[projection() for _ in range(3)],
                                                expert_classes=descriptors())
    class Widths(rf._LutClassKernel):
        def work_shape(self, mode, tokens, index, parameters):
            if mode not in (0, 2):
                raise AssertionError("the binding has no route-preserving projection")
            return ((8, 64)[index] if mode == 0 else 128), 6
    adapter = dataclasses.replace(adapter, dispatch_resources=dataclasses.replace(
        adapter.dispatch_resources, kernel=Widths("value", object())))
    for counts, expected in (([9, 8, 0, 3], [0, 2, 3, 3, 4]),
                             ([0, 17, 1, 2], [0, 0, 3, 4, 5])):
        ids = torch.tensor([e for e, count in enumerate(counts) for _ in range(count)],
                           dtype=torch.int32).flip(0).reshape(-1, 1)
        weights = torch.arange(ids.numel(), dtype=torch.float32).reshape_as(ids)
        routing = adapter._routing(ids, weights)
        assert routing.superblocks(8).tolist() == expected
        for width in (64, 128):
            prefix = [0]
            for count in counts:
                prefix.append(prefix[-1] + (count + width - 1) // width)
            assert routing.superblocks(width).tolist() == prefix
        assert routing.offsets.diff().tolist() == counts
        assert torch.equal(routing.rw_sorted, weights.flatten()[routing.flat_sorted.long()])
        with pytest.raises(GrammarError):
            routing.superblocks(16)


@pytest.mark.parametrize("mixed", [False, True], ids=["uniform", "classes"])
@pytest.mark.parametrize("entry", ["forward", "gate_up", "down_routes"])
def test_outstanding_launch_counters_are_private(monkeypatch, mixed, entry):
    from types import SimpleNamespace

    allow_cpu(monkeypatch)
    pending = []
    native = SimpleNamespace(routed_fused_forward=lambda *args: pending.append(args[25]),
                             token_sum=lambda *args: None)
    monkeypatch.setattr(rf, "_ext", lambda library: native)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(rf, "_sm_count", lambda index: 1)
    rates = (3, 3, 4, 4) if mixed else (4, 4)
    classes = descriptors() if mixed else descriptors(((0, 2, 1024),))
    adapter = rf.FusedRoutedWindowMoE.from_bundles(*[projection(rates) for _ in range(3)],
                                                    expert_classes=classes)
    issue = adapter if entry == "forward" else getattr(adapter, entry)
    ids = torch.arange(len(rates), dtype=torch.int32).view(-1, 1)
    args = (torch.zeros(len(rates), 128, dtype=torch.bfloat16), ids, torch.ones_like(ids).float())
    issue(*args)
    first = pending.copy()
    assert first
    if not mixed:
        assert [c.item() for c in first] == [0] * len(first)
    for counter in first:
        counter.fill_(123)
    issue(*args)
    assert len(pending) == 2 * len(first)
    assert [c.item() for c in first] == [123] * len(first)


@pytest.mark.parametrize("layout", ["legacy", "piece_major"])
@pytest.mark.parametrize("flat", [False, True])
def test_routed_row_extent_covers_last_padded_tile(layout, flat):
    b = dataclasses.replace(projection((4, 4), family="e4m3", rows=576), word_layout=layout)
    required = 2 * (16 * 4 * 128)
    rows = b.words_all.reshape(2, required)
    for width in (required, required - 4):
        words = rows[:, :width].contiguous()
        probe = dataclasses.replace(b, words_all=words.flatten() if flat else words,
            word_off=torch.tensor([0, width]), total_words=torch.full((2,), width))
        why = rf._run_stack_reason("gate", probe, 2)
        if width == required:
            assert why is None
        else:
            assert why and "gate" in why and str(width) in why and str(required) in why


def test_routed_extent_checks_each_declared_total():
    b = projection((4, 4))
    assert rf._run_stack_reason("down", b, 2) is None
    b.total_words[1] -= 1
    why = rf._run_stack_reason("down", b, 2)
    assert why and "total_words" in why and "8191" in why and "8192" in why

def _axis_unit(family, rates):
    from tessera.kernel_window_gemv import Plan, WindowGemvUnit, repack_window_body

    rep = repack_window_body(torch.zeros(1, len(rates), dtype=torch.int64), rates)
    return WindowGemvUnit(rep, torch.zeros(1 << 14), torch.ones(1), 14, Plan(), family=family,
        codes_of_state=torch.zeros(1 << 14, dtype=torch.uint8), native=torch.zeros(256, dtype=torch.uint8))


@pytest.mark.parametrize("family", ["value", "e4m3"])
def test_uniform_axis_preserves_each_experts_rate_placement(family):
    from tessera.native_window_moe import WindowUnitAxis

    axis = WindowUnitAxis(2, ("gate",), family=family)
    for expert, pattern in enumerate(((1, 2), (2, 1))):
        axis.put("gate", expert, _axis_unit(family, pattern * 64))
    slot = axis.finish()["gate"]
    even, odd = list(range(0, 128, 2)), list(range(1, 128, 2))
    assert slot["perm"].tolist() == [even + odd, odd + even]
    assert torch.equal(slot["runs"][0], slot["runs"][1])
    bundle = PreparedGroupedWindowGemm(
        words_all=slot["words"], table_all=slot["table"], codes_all=slot["codes"],
        native_all=slot["native"], scale_all=slot["scale"], runs_all=slot["runs"],
        init_all=slot["init"], has_init=slot["has_init"], word_off=slot["word_off"],
        tile_words=slot["tile_words"], total_words=slot["total_words"], run_off=slot["run_off"],
        perm_all=slot["perm"], rows=slot["rows"], cols=slot["cols"], experts=2,
        window_bits=slot["window_bits"], family=family, block_m=32, block_n=64, block_k=64)
    assert rf._run_stack_reason("gate", bundle, 2) is None
    _runs, bdesc, _, _ = rf.projection_tables(bundle)
    for expert in (0, 1):
        assert torch.equal(bdesc[expert], rf.block_desc(slot["perm"][expert:expert + 1], 64, 128)[0])
    assert not torch.equal(bdesc[0], bdesc[1])


@pytest.mark.parametrize("mixed", [False, True], ids=["uniform", "flat"])
def test_axis_refuses_unrepresentable_word_off(mixed):
    from tessera.errors import GrammarError
    from tessera.native_window_moe import WindowUnitAxis

    width = 1 << 30
    for first in (width - 1, width):
        widths = [first, width, width - 1] if mixed else [first] * 3
        axis = WindowUnitAxis(3, ("gate",), family="value",
            word_runs={"gate": [(w, 1) for w in widths]} if mixed else None)
        unit = _axis_unit("value", (4,) * 128)
        def place():
            for expert, words in enumerate(widths):
                unit.rep.words = torch.empty(words, device="meta", dtype=torch.int32)
                axis.put("gate", expert, unit)
            return axis.finish()["gate"]["word_off"]
        if first < width:
            assert place().dtype == torch.int32
        else:
            with pytest.raises(GrammarError, match=r"word_off.*2147483648.*int32"):
                place()


def test_uniform_resident_inventory_excludes_the_unused_scale(monkeypatch):
    allow_cpu(monkeypatch)
    adapter = rf.FusedRoutedWindowMoE.from_bundles(*(projection((4, 4)) for _ in range(3)),
                                                   expert_classes=descriptors(((0, 2, 1024),)))
    assert adapter.uniform.empty.numel() == 0
    held = dict(adapter.named_tables())
    assert held["routed_classes.table_gate"] is adapter.table_gate
    assert all(t.numel() for t in held.values())
