"""Saved stitched pure-schedule BF16 bits, including changed graph populations.

Parent invocation: pytest -q -rA -n 2 --dist worksteal --durations=20
 tests/test_routed_window_classes_cuda.py (GB10 serving image, native threads one).
The same file's CPU fixture control is the dry run before GPU submission.
"""
import dataclasses
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tessera import routed_fused as rf
from tessera.native_window_moe import PackedWindowMoeBundles
from routed_window_classes_cuda_support import _packed, _packed_indexed_multiclass, _pure_launch, EXPERTS, HIDDEN, INTER


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="native class dispatch needs CUDA")


def test_cpu_same_entry_fixture_shapes_and_storage_reads():
    for family in ("value", "e4m3"):
        packed = _packed(family, three=True, device="cpu")
        assert packed.experts == EXPERTS
        for role in (packed.gate, packed.up, packed.down):
            assert role.words_all.numel() == sum(role.total_words.tolist())
            assert role.words_all[:8].numel() == 8
            assert role.runs_all[:1].shape[-1] == 4
        assert packed.expert_classes[1]["q256"]["w2"] == [896]
    for counts in ([1, 1, 1, 1, 1, 1, 1, 1], [2, 2, 1, 1, 1, 1, 0, 0],
                   [3, 2, 1, 1, 1, 0, 0, 0]):
        ids = _population(1, 8, counts, device="cpu")
        assert ids.shape == (1, 8)
        assert torch.bincount(ids.reshape(-1).long(), minlength=8).tolist() == counts


def _saved_reference(packed, x, ids, weights, *, input_weight=False, shared=None):
    """Stitch pure-class route outputs, then use the saved fixed-order sum."""
    routed = torch.empty(ids.numel(), HIDDEN, device=x.device, dtype=torch.bfloat16)
    flat_ids = ids.reshape(-1)
    for desc in packed.expert_classes:
        start, end = desc["start"], desc["end"]
        take = torch.where((flat_ids >= start) & (flat_ids < end))[0]
        if take.numel() == 0:
            continue
        gate, up, down = (rf.grouped_class_view(role, start, end)
                          for role in (packed.gate, packed.up, packed.down))
        pure_desc = [{"start": 0, "end": end - start, "q256": desc["q256"]}]
        pure = rf.FusedRoutedWindowMoE.from_bundles(gate, up, down, expert_classes=pure_desc)
        local_ids = (flat_ids[take] - start).reshape(-1, 1)
        rw = weights.reshape(-1)[take].reshape(-1, 1)
        xin = x[take // ids.shape[1]]
        if input_weight:
            xin = xin * rw.to(xin.dtype)
        routing = pure._routing(local_ids, rw)
        xq, a1 = pure._quantized(xin, None, len(take))
        act = torch.empty(len(take), INTER, device=x.device, dtype=torch.bfloat16)
        _pure_launch(pure, 0, xq, a1, routing, act, weight=False)
        aq, a2 = pure._quantized(act, None, len(take))
        output = torch.empty(len(take), HIDDEN, device=x.device, dtype=torch.bfloat16)
        _pure_launch(pure, 2, aq, a2, routing, output, weight=not input_weight)
        routed[take] = output
    out = torch.empty_like(x)
    lib = rf._ext(rf.library_for(packed.family))
    if shared is None:
        lib.token_sum(routed, out, ids.shape[1])
    else:
        lib.token_sum_shared(routed, shared, out, ids.shape[1])
    return out.clone()


def _population(tokens, top_k, counts, *, device="cuda"):
    cycle = torch.tensor([e for e, count in enumerate(counts) for _ in range(count)], dtype=torch.int32)
    flat = cycle.repeat((tokens * top_k + len(cycle) - 1) // len(cycle))[:tokens * top_k]
    # Put experts in non-storage order, without moving top-k weights/positions.
    return flat.flip(0).reshape(tokens, top_k).to(device)


@cuda
@pytest.mark.parametrize("family", ["value", "e4m3"])
@pytest.mark.parametrize("tokens", [1, 16, 2048, 4096])
@pytest.mark.parametrize("reverse", [False, True])
def test_saved_pure_bits_eager_and_changed_population_replay(family, tokens, reverse, monkeypatch):
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3")
    for three in (False, True):
        packed = _packed(family, three=three)
        adapter = packed.adapter()
        if reverse:
            adapter = dataclasses.replace(adapter, class_issue_order=tuple(reversed(range(len(adapter.classes)))))
        k = 8  # All population ratios are exact, also at M1.
        x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.05
        rw = torch.linspace(0.1, 0.9, tokens * k, device="cuda").reshape(tokens, k)
        populations = ([8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 8],
                       [1, 1, 1, 1, 1, 1, 1, 1], [2, 2, 1, 1, 1, 1, 0, 0],
                       [3, 2, 1, 1, 1, 0, 0, 0])
        routes = [_population(tokens, k, counts) for counts in populations]
        saved = [_saved_reference(packed, x, ids, rw) for ids in routes]
        for ids, expected in zip(routes, saved):
            assert torch.equal(adapter(x, ids, rw, swiglu_limit=2.0), expected)
        ids = routes[0].clone()
        adapter(x, ids, rw, swiglu_limit=2.0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = adapter(x, ids, rw, swiglu_limit=2.0)
        for route, expected in zip(routes + list(reversed(routes)), saved + list(reversed(saved))):
            ids.copy_(route)
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured, expected)


@cuda
@pytest.mark.parametrize("family", ["value", "e4m3"])
def test_uniform_identity_matches_old_pure_and_input_weight_shared(family, monkeypatch):
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "e4m3")
    mixed = _packed(family)
    roles = [rf.grouped_class_view(role, 0, 4) for role in (mixed.gate, mixed.up, mixed.down)]
    desc = [{"start": 0, "end": 4, "q256": mixed.expert_classes[0]["q256"]}]
    packed = PackedWindowMoeBundles(*roles, family=family, expert_classes=desc)
    adapter = packed.adapter()
    x = torch.randn(16, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.05
    ids = torch.arange(16, device="cuda", dtype=torch.int32).remainder(4).reshape(16, 1)
    rw = torch.linspace(0.1, 0.9, 16, device="cuda").reshape(16, 1)
    shared = torch.randn_like(x)
    for input_weight in (False, True):
        expected = _saved_reference(packed, x, ids, rw, input_weight=input_weight, shared=shared)
        actual = adapter(x, ids, rw, swiglu_limit=2.0, shared=shared,
                         apply_router_weight_on_input=input_weight)
        assert torch.equal(actual, expected)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = adapter(x, ids, rw, swiglu_limit=2.0, shared=shared,
                               apply_router_weight_on_input=input_weight)
        for _ in range(2):
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured, expected)


def _assert_indexed_multiclass_layout(adapter):
    assert adapter.uniform is None
    assert adapter.table_gate is None and adapter.table_up is None
    c0, c1 = adapter.classes
    assert c0.table_gate is c0.table_up and tuple(c0.table_gate.shape) == (2, rf.TABLE_ENTRIES)
    assert c0.table_idx_gate is None and c0.table_idx_up is None and c0.table_idx_down is None
    assert c1.table_gate is c1.table_up and tuple(c1.table_gate.shape) == (4, rf.TABLE_ENTRIES)
    assert c1.table_gate.untyped_storage().nbytes() == 4 * c1.table_gate.element_size() * rf.TABLE_ENTRIES
    assert c1.table_idx_gate is not None and c1.table_idx_up is not None
    assert c1.table_idx_gate is not c1.table_idx_up
    assert c1.table_idx_gate.dtype == torch.int32 and c1.table_idx_up.dtype == torch.int32
    assert c1.table_idx_gate.tolist() == [0, 2, 0] and c1.table_idx_up.tolist() == [2, 0, 2]
    assert c1.table_down is c0.table_down is adapter.table_down
    assert tuple(c0.table_down.shape) == (1, rf.TABLE_ENTRIES) and c1.table_idx_down is None
    ptr = c1.table_gate.untyped_storage().data_ptr()
    assert c0.table_gate.untyped_storage().data_ptr() == ptr == c0.table_down.untyped_storage().data_ptr()


def test_cpu_indexed_multiclass_bank_dispatches_crossed_indices_through_custom_op(monkeypatch):
    """tessera#3212: two classes (2 and 3 experts) with gate AB|ACA, up AB|CAC, down DD|DDD
    form a 4-row bank (U_stack > E_class) and forward crossed indices through tessera::routed_window_classes."""
    launches = []

    class Library:
        def routed_fused_forward(self, *args, **kwargs):
            launches.append((int(args[0]), tuple(args[6].shape), tuple(args[7].shape),
                             args[6].data_ptr(), args[7].data_ptr(), kwargs))

        def token_sum(self, routed, out, top_k):
            out.zero_()

    monkeypatch.setattr(rf, "fused_routed_window_supported", lambda *_: None)
    monkeypatch.setattr(rf, "_ext", lambda _lib: Library())
    monkeypatch.setattr(rf, "_sm_count", lambda _idx: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    packed = _packed_indexed_multiclass("value", device="cpu")
    adapter = packed.adapter()
    _assert_indexed_multiclass_layout(adapter)
    c1 = adapter.classes[1]
    x = torch.zeros(2, HIDDEN, dtype=torch.bfloat16)
    ids = _population(2, 5, [1, 1, 1, 1, 1], device="cpu")
    rw = torch.ones(2, 5, dtype=torch.float32)
    out = adapter(x, ids, rw, swiglu_limit=2.0)
    assert out.shape == (2, HIDDEN) and len(launches) == 4
    m0_c0, m0_c1, m2_c0, m2_c1 = launches
    assert (m0_c0[0], m0_c0[1], m0_c0[2], m0_c0[5]) == (0, (2, rf.TABLE_ENTRIES), (2, rf.TABLE_ENTRIES), {})
    assert (m0_c1[0], m0_c1[1], m0_c1[2]) == (0, (4, rf.TABLE_ENTRIES), (4, rf.TABLE_ENTRIES))
    assert m0_c1[3] == m0_c1[4] and set(m0_c1[5]) == {"table_idx0", "table_idx1"}
    i0, i1 = m0_c1[5]["table_idx0"], m0_c1[5]["table_idx1"]
    assert i0.data_ptr() == c1.table_idx_gate.data_ptr() and i1.data_ptr() == c1.table_idx_up.data_ptr()
    assert i0.tolist() == [0, 2, 0] and i1.tolist() == [2, 0, 2]
    assert (m2_c0[0], m2_c0[1], m2_c0[5]) == (2, (1, rf.TABLE_ENTRIES), {})
    assert (m2_c1[0], m2_c1[1], m2_c1[5]) == (2, (1, rf.TABLE_ENTRIES), {})


@cuda
@pytest.mark.parametrize("family,choice", [("value", None), ("e4m3", "f16"), ("e4m3", "e4m3")])
def test_indexed_multiclass_bank_matches_expanded_eager_and_graph_replay(family, choice, monkeypatch):
    """tessera#3212: indexed multi-class dispatch (U_stack=4 > E_class, crossed indices) matches
    independent expanded tables bit-for-bit in eager mode and CUDA graph replay with changed routes."""
    if choice is not None:
        monkeypatch.setenv(rf.ENV_E4M3_MMA, choice)
    packed = _packed_indexed_multiclass(family, device="cuda")
    adapter = packed.adapter()
    _assert_indexed_multiclass_layout(adapter)

    def expanded_banks(tables, experts, classes):
        by_class = [[t.expand(experts, -1)[c["start"]:c["end"]].clone() for t in tables] for c in classes]
        return (None,) * len(tables), by_class, [(None,) * len(tables) for _ in classes]

    monkeypatch.setattr(rf, "indexed_table_banks", expanded_banks)
    reference = rf.FusedRoutedWindowMoE.from_bundles(
        packed.gate, packed.up, packed.down, expert_classes=packed.expert_classes)
    assert tuple(reference.classes[1].table_gate.shape) == (3, rf.TABLE_ENTRIES)
    assert all(getattr(c, f"table_idx_{r}") is None for c in reference.classes for r in ("gate", "up", "down"))

    tokens, k = 16, 5
    x = torch.randn(tokens, HIDDEN, generator=torch.Generator().manual_seed(3212)).to("cuda", torch.bfloat16) * 0.05
    rw = torch.linspace(0.1, 0.9, tokens * k, device="cuda").reshape(tokens, k)
    populations = ([1, 1, 1, 1, 1], [3, 2, 0, 0, 0], [0, 0, 2, 2, 1], [0, 1, 2, 0, 2], [2, 0, 1, 1, 1])
    routes = [_population(tokens, k, counts) for counts in populations]
    expected = [reference(x, ids, rw, swiglu_limit=2.0).clone() for ids in routes]
    for ids, want in zip(routes, expected):
        got = adapter(x, ids, rw, swiglu_limit=2.0)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    ids_buf = routes[0].clone()
    adapter(x, ids_buf, rw, swiglu_limit=2.0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = adapter(x, ids_buf, rw, swiglu_limit=2.0)
    for route, want in zip(routes + list(reversed(routes)), expected + list(reversed(expected))):
        ids_buf.copy_(route)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured.view(torch.int16), want.view(torch.int16))
