"""Exercise rank-local WINDOW loads and routing on CPU with real checkpoint wires."""
from functools import cache
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from _routed_classes_plugin_fixture import EXPERTS, HIDDEN, INTERMEDIATE, ROLES, wire_fixture
from serving_nvfp4_moe_route_support import _layer, unit_id
from window_lut_reference import window_blob
from window_nvfp4_serving_support import install_moe_protocol

from tessera import regdirect_op, routed_class_dispatch, routed_fused, routed_fused_e2m1
from tessera.compact_prep import parse_compact_expert
from tessera.errors import GrammarError
from tessera.export_serving import routed_stack_resident_bytes
from tessera.fused_frame import pack_fused
from tessera.metadata import FP8_T2, NVFP4_T2, REGDIRECT_LIBRARY, routed_native_library
from tessera.serving import backend, moe_route, native_ops, nvfp4_moe_route
from tessera.serving.dispatch_spec import e2m1_rank_shape_reason
from tessera.serving.residency import resident_storage_bytes
from tessera.unit_codec import served_table_sha256

FAMILIES = ("nvfp4", NVFP4_T2, "e4m3", "value", FP8_T2)


@cache
def checkpoint(kind):
    if kind == FP8_T2:
        scheme, wires = wire_fixture("e4m3", "fragment")
        return dict(scheme, activation_contract=FP8_T2, native_library=REGDIRECT_LIBRARY), wires
    if kind in ("value", "e4m3"):
        return wire_fixture(kind)
    source, _ = wire_fixture("e4m3")
    scheme = dict(source, family="TESSERA_NVFP4", grid="E2M1x2", plane="LUT", groups={})
    if kind == NVFP4_T2:
        scheme.update(activation_contract=kind)
    wires = {}
    for slot, logical in enumerate(scheme["expert_ids"]):
        for group, index, shard, name, rows, cols in ROLES:
            rung = source["groups"][group]["q256"][slot][index]
            blob = window_blob(rung, rows=rows, cols=cols, name=unit_id(logical, shard),
                               seed=slot, global_scale=logical + 1.)
            wires[slot, shard] = pack_fused([(name, rows, blob)])
    for group, desc in source["groups"].items():
        stride = max(len(w) for (_, s), w in wires.items() if (s == "w2") == (group == "w2"))
        scheme["groups"][group] = dict(desc, wire_stride=stride)
    return scheme, wires


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    install_moe_protocol(monkeypatch)
    monkeypatch.setattr(moe_route, "_require_cuda_load", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: SimpleNamespace(multi_processor_count=1))
    monkeypatch.setattr(regdirect_op.ResidentRegDirect, "_warm", lambda *_: None)
    monkeypatch.setattr(backend, "require_platform_backs", lambda *_: None)
    monkeypatch.setattr(backend, "probed_platform_token", lambda *_: "sm_121")
    monkeypatch.setattr(native_ops, "require_window_nvfp4_t2_device", lambda *_: None)
    monkeypatch.setattr(routed_fused, "fused_routed_window_supported", lambda *_: None)
    monkeypatch.setattr(routed_fused, "_ext", lambda *_: None)
    monkeypatch.setattr(routed_fused_e2m1, "fused_routed_e2m1_supported", lambda *_: None)
    monkeypatch.setattr(routed_fused_e2m1, "_ext", lambda: None)


def make_method(kind, size=2, rank=0, tp=1, *, placement=None, **parallel):
    scheme, _ = checkpoint(kind)
    layer = _layer(tp)
    layer.global_num_experts = EXPERTS
    layer.expert_map = placement
    config = layer.moe_config.moe_parallel_config
    config.ep_size, config.ep_rank, config.use_ep = size, rank, size > 1
    vars(config).update(parallel)
    builder = (nvfp4_moe_route.build_tessera_nvfp4_moe_method if scheme["grid"] == "E2M1x2"
               else moe_route.build_tessera_moe_method)
    return builder(scheme, "model.mlp.experts", "resident", layer), layer


def build(kind, size=2, rank=0, tp=1, *, count=None, **parallel):
    method, layer = make_method(kind, size, rank, tp, **parallel)
    local_experts = EXPERTS // size if count is None else count
    method.create_weights(layer, local_experts, HIDDEN, INTERMEDIATE // tp, torch.bfloat16)
    return method, layer


@pytest.mark.parametrize("size", [2, 4, 8])
def test_create_weights_reads_layer_global_count(size):
    _, layer = build("nvfp4", size)
    assert layer.tessera_w2_wire_len.shape == (EXPERTS // size,)


def test_create_weights_reads_moe_global_count():
    method, layer = make_method("nvfp4")
    del layer.global_num_experts
    layer.moe_config.num_experts = EXPERTS
    method.create_weights(layer, EXPERTS // 2, HIDDEN, INTERMEDIATE, torch.bfloat16)
    assert layer.tessera_w2_wire_len.shape == (EXPERTS // 2,)


@pytest.mark.parametrize("source", ["extra", "layer", "moe"])
@pytest.mark.parametrize("bad,reason", [(EXPERTS + 1, "disagree"), (float(EXPERTS), "integer"),
                                        (str(EXPERTS), "integer"), (True, "integer")])
def test_create_weights_checks_each_global_count(source, bad, reason):
    method, layer = make_method("nvfp4")
    layer.global_num_experts = bad if source == "layer" else EXPERTS
    layer.moe_config.num_experts = bad if source == "moe" else EXPERTS
    with pytest.raises(ValueError, match=f"global_num_experts.*{reason}"):
        method.create_weights(layer, EXPERTS // 2, HIDDEN, INTERMEDIATE, torch.bfloat16,
                              global_num_experts=bad if source == "extra" else EXPERTS)


@pytest.mark.parametrize("kind", FAMILIES)
def test_create_weights_checks_layer_count_against_sidecar(kind):
    method, layer = make_method(kind)
    layer.global_num_experts = EXPERTS + 1
    with pytest.raises(ValueError, match=f"global_num_experts={EXPERTS + 1}, sidecar declares {EXPERTS}"):
        method.create_weights(layer, EXPERTS // 2, HIDDEN, INTERMEDIATE, torch.bfloat16)


@pytest.mark.parametrize("rank", [None, False, "0", 0.0])
def test_ep_requires_an_integer_rank(rank):
    method, layer = make_method("nvfp4", size=1, rank=None)
    del layer.global_num_experts
    method.create_weights(layer, EXPERTS, HIDDEN, INTERMEDIATE, torch.bfloat16)
    assert layer.tessera_w2_wire_len.shape == (EXPERTS,)
    with pytest.raises(ValueError, match="ep_rank"):
        make_method("nvfp4", rank=rank)


def load(kind, method, layer, owned, omit=None):
    scheme, wires = checkpoint(kind)
    assert layer.tessera_w13_wire_len.shape == (len(owned), 2)
    assert layer.tessera_w2_wire_len.shape == (len(owned),)
    for (slot, shard), blob in reversed(list(wires.items())):
        logical = scheme["expert_ids"][slot]
        group = "w2" if shard == "w2" else "w13"
        for suffix in (("wire", "input_global_scale") if kind == "nvfp4" else ("wire",)):
            if omit == (logical, shard, suffix):
                continue
            param = getattr(layer, f"{group}_{suffix}")
            value = (torch.frombuffer(bytearray(blob), dtype=torch.uint8) if suffix == "wire"
                     else torch.tensor([logical + 1.]))
            args = (param, value, suffix, shard, slot)
            if logical not in owned:
                assert param.weight_loader(*args) is None
            assert param.weight_loader(*args, return_success=True) is (logical in owned)
    method.process_weights_after_loading(layer)


@pytest.mark.parametrize("kind", FAMILIES)
@pytest.mark.parametrize("size", [2, 4, 8])
def test_rank_load_and_dispatch(kind, size):
    scheme, _ = checkpoint(kind)
    ids = torch.tensor([[0, 1], [3, 0], [-1, 5], [7, 7], [-1, -1]])
    weights = torch.tensor([[.25, .75], [.5, .25], [1., .5], [.5, .5], [1., 1.]])
    x = torch.arange(1, 6).bfloat16()[:, None].expand(-1, HIDDEN).contiguous()
    result = torch.zeros_like(x)
    shared_calls = []

    def shared(rows):
        shared_calls.append(rows)
        return rows * 3

    ranks = [(size, r) for r in range(size)]
    for degree, rank in [*ranks, (1, 0)]:
        n = EXPERTS // degree
        owned = list(range(rank * n, (rank + 1) * n))
        placement = None
        if degree in (2, 8):
            if degree == 2:
                owned = ([7, 0, 2, 5], [6, 1, 4, 3])[rank]
            placement = torch.full((EXPERTS,), -1, dtype=torch.int32)
            placement[owned] = torch.arange(n, dtype=torch.int32)
        method, layer = build(kind, degree, rank, placement=placement)
        load(kind, method, layer, owned)
        assert not method.is_monolithic and not method.supports_eplb
        with pytest.raises(ValueError, match="external top-k"):
            method.apply_monolithic(layer, x, None)
        storage = [e for e in scheme["expert_ids"] if e in owned]
        inverse = dict(method.resident_tensors(layer)).get("tessera_expert_inverse")
        if n > 1:
            assert inverse.dtype == torch.int32
            assert inverse.tolist() == [storage.index(e) for e in owned]
        else:
            assert inverse is None
        calls = []

        def kernel(self, rows, experts, scores, **options):
            assert ((experts >= 0) & (experts < n)).all()
            assert options == dict(apply_router_weight_on_input=False, swiglu_limit=10.)
            assert rows.data_ptr() == x.data_ptr() and experts.shape == scores.shape == ids.shape
            calls.append((experts, scores))
            gain = (torch.tensor(storage)[experts] + 1) * scores
            return (rows * gain.sum(1, keepdim=True)).to(rows.dtype)

        owner = layer.tessera_routed_fused if hasattr(layer, "tessera_routed_fused") else method._native
        if kind == "nvfp4":
            assert owner.gate.global_all.tolist() == [e + 1 for e in storage]
            assert float(owner.gs13) == pytest.approx(min(owned) + 1.)
        with pytest.MonkeyPatch.context() as patch:
            if kind == FP8_T2:
                assert owner.compact_key is None

                def dispatch(rows, experts, scores, *args):
                    resources = routed_class_dispatch.resolve_dispatch_resources(args[-3])
                    assert resources.kernel.top_k == experts.shape[1]
                    return kernel(owner, rows, experts, scores, apply_router_weight_on_input=args[-2],
                                  swiglu_limit=args[-1])
                patch.setattr(regdirect_op, "routed_regdirect_classes", dispatch)
            else:
                patch.setattr(type(owner), "__call__", kernel)
            if degree == 1:
                unpadded = weights.masked_fill(ids == -1, 0)
                expected = method.apply(layer, x, unpadded, ids.clamp_min(0), shared, x)
                assert torch.equal(result, expected)
                assert torch.equal(result + shared(x), expected + x * 3)
                assert len(shared_calls) == 1
                continue

            def apply(routes):
                return method.apply(layer, x, weights, routes, shared, x)

            for bad in (-2, EXPERTS):
                with pytest.raises(ValueError, match="expert"):
                    apply(torch.full_like(ids, bad))
            remote = torch.full_like(ids, next(e for e in range(EXPERTS) if e not in owned))
            for count, empty in enumerate((remote, torch.full_like(ids, -1)), 1):
                assert not apply(empty).view(torch.int16).any()
                assert len(calls) == count
                experts, scores = calls[-1]
                assert (experts == storage.index(owned[0])).all() and not scores.any()
            apply(torch.full_like(ids, owned[0], dtype=torch.int32))
            assert torch.equal(calls[-1][1], weights)
            result += apply(ids)
            assert len(calls) == 4
    expected = x * ((ids + 1) * weights).sum(1, keepdim=True)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_top_six_keeps_local_slots_and_reuses_the_smallest_local_expert(size):
    ids = torch.tensor([[3, 5, 0, 3, 2, -1], [7, 7, 1, 2, 4, 6], [3, 5, 0, 3, 2, -1]])
    weights = (torch.arange(1., 7.) / 16).expand_as(ids)
    x = torch.tensor([[1.], [2.], [1.]], dtype=torch.bfloat16)
    reference = x * torch.tensor([sum((e + 1) * (k + 1) for k, e in enumerate(row)) / 16
                                  for row in ids.tolist()])[:, None]
    for degree in (1, size):
        total = torch.zeros_like(x)
        for rank in range(degree):
            owned = list(range(rank, EXPERTS, degree))[::-1]
            placement = torch.tensor([owned.index(e) if e in owned else -1 for e in range(EXPERTS)])
            method, layer = build("nvfp4", degree, rank, placement=placement)
            method._finish_experts(x.device)
            if degree == 1:
                owned = list(range(EXPERTS))  # EP1 uses global IDs before the storage inverse.
            storage = [e for e in checkpoint("nvfp4")[0]["expert_ids"] if e in owned]

            def kernel(rows, experts, scores, **options):
                assert rows.data_ptr() == x.data_ptr() and experts.shape == scores.shape == ids.shape
                assert experts.is_contiguous() and scores.is_contiguous() and scores.dtype == weights.dtype
                out = torch.zeros_like(rows)
                for i, row in enumerate(ids.tolist()):
                    donor = next((e for e in owned if e in row), owned[0])
                    for k, e in enumerate(row):
                        assert experts[i, k] == storage.index(e if e in owned else donor)
                        assert scores[i, k] == (weights[i, k] if e in owned else 0)
                        out[i] += rows[i] * (storage[experts[i, k]] + 1) * scores[i, k]
                return out

            total += method._run_experts(kernel, layer, x, ids, weights, 10.)
        assert torch.equal(total.view(torch.int16), reference.bfloat16().view(torch.int16))


@pytest.mark.parametrize("capturing", [False, True])
def test_routing_has_no_host_reads_or_dynamic_slots(monkeypatch, capturing):
    x = torch.tensor([[2.]])
    ids, weights = torch.tensor([[5, -1]], dtype=torch.int32), torch.tensor([[.25, 1.]])
    mapping = torch.tensor([-1, 0, -1, 1, -1, 2, -1, 3])
    for size, placement, donor in ((2, mapping, 2), (2, None, 0), (1, torch.arange(EXPERTS).flip(0), 5)):
        method, layer = build("nvfp4", size, placement=placement)
        checks, calls = [], []

        def kernel(rows, experts, scores, **options):
            calls.append((rows, experts, scores))
            return rows

        def run(routes, valid):
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
                patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
                patch.setattr(torch, "_assert_async", lambda ok, msg: checks.append((ok, msg)))
                for op in ("tolist", "item", "cpu", "numpy", "__bool__", "nonzero", "index_add_"):
                    patch.setattr(torch.Tensor, op, lambda *a, name=op, **kw: pytest.fail(name))
                patch.setattr(torch, "nonzero", lambda *a, **kw: pytest.fail("torch.nonzero"))
                result = method._run_experts(kernel, layer, x, routes, weights, 10.)
            assert len(checks) == 1
            ok, msg = checks.pop()
            assert ok.dtype == torch.bool and torch.equal(ok, torch.tensor(valid))
            assert msg == "invalid expert_map or expert IDs"
            assert ((calls[-1][1] >= 0) & (calls[-1][1] < EXPERTS // size)).all()
            return result

        out = run(ids, True)
        (rows, experts, scores), = calls
        assert rows is x and experts.dtype == ids.dtype and experts.tolist() == [[donor, donor]]
        assert scores.tolist() == [[.25 if donor else 0., 0.]]
        assert torch.equal(out, x if donor else torch.zeros_like(x))
        for bad in (-2, EXPERTS):
            run(torch.full_like(ids, bad), False)
        if size > 1 and placement is not None:
            for bad in (-2, EXPERTS // size):
                layer.expert_map = placement.clone()
                layer.expert_map[5] = bad
                run(ids, False)


def test_replaced_expert_map_must_be_a_bounded_vector_on_the_input_device():
    method, layer = build("nvfp4")
    x, ids = torch.ones(1, 2), torch.tensor([[0, 1]])
    mapping = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1])

    def kernel(*args, **kwargs):
        pytest.fail("invalid expert_map reached the owner")

    for bad in (mapping[:-1], mapping[None], mapping.float(), mapping.to("meta"),
                mapping.masked_fill(mapping == 0, -2), mapping.masked_fill(mapping == 1, 4),
                mapping.masked_fill(mapping == 3, 4)):
        layer.expert_map = bad
        with pytest.raises(ValueError, match="expert_map"):
            method._run_experts(kernel, layer, x, ids, x, 10.)


def test_input_weighting_masks_empty_rows_after_the_kernel():
    method, layer = build("nvfp4")
    layer.apply_router_weight_on_input = True
    x, ids = torch.tensor([[4.], [float("nan")], [-1.]]), torch.tensor([[2], [7], [-1]])

    def kernel(rows, experts, scores, **options):
        assert rows is x and options == dict(swiglu_limit=10., apply_router_weight_on_input=True)
        assert experts.tolist() == [[2], [0], [0]] and scores.tolist() == [[.5], [0.], [0.]]
        return rows * scores

    out = method._run_experts(kernel, layer, x, ids, torch.full_like(x, .5), 10.)
    assert torch.equal(out.view(torch.int32), torch.tensor([[2.], [0.], [0.]]).view(torch.int32))


@pytest.mark.parametrize("kind", FAMILIES)
def test_missing_wire_and_parallel_contract(kind):
    method, layer = build(kind)
    with pytest.raises(ValueError, match="expert"):
        param = layer.w2_wire
        param.weight_loader(param, torch.empty(0), "wire", "w2", EXPERTS, True)
    with pytest.raises((GrammarError, ValueError), match="wire length"):
        load(kind, method, layer, range(4), omit=(2, "w1", "wire"))
    if kind == "nvfp4":
        with pytest.raises(ValueError, match="input_global_scale"):
            load(kind, *build(kind), range(4), omit=(3, "w2", "input_global_scale"))
    for kwargs, reason in ((dict(enable_eplb=True), "enable_eplb"), (dict(use_ep=False), "use_ep"),
                           (dict(count=5), "local_experts"), (dict(rank=2), "ep_rank")):
        with pytest.raises(ValueError, match=reason):
            build(kind, **kwargs)
    if kind in (NVFP4_T2, FP8_T2):
        with pytest.raises(ValueError, match="full-logical-K"):
            build(kind, tp=2)
    else:
        load(kind, *build(kind, tp=2), range(4))


@pytest.mark.parametrize("size", [2, 4, 8])
def test_full_k_geometry(size):
    from tessera.expert_parallel import validate_ep_topology

    assert validate_ep_topology(384, size, size - 1) == (384 - 384 // size, 384)
    assert e2m1_rank_shape_reason(5120, 2304, tp_size=1) is None
    for tp in (4, 8):
        assert e2m1_rank_shape_reason(5120, 2304, tp_size=tp) is not None


def test_map_and_class_projection():
    from tessera.expert_parallel import ep_map_from_layer, ep_slice_expert_classes

    scheme, _ = checkpoint("nvfp4")
    mapping = torch.tensor([2, 0, -1, -1, 3, -1, -1, 1])
    owned, ids = ep_map_from_layer(mapping, 8, 4, 1, 2)
    assert ids == (1, 7, 0, 4) and owned == {1: 0, 7: 1, 0: 2, 4: 3}
    classes, storage, inverse = ep_slice_expert_classes(scheme["expert_classes"], scheme["expert_ids"], owned)
    assert [(c["start"], c["end"]) for c in classes] == [(0, 2), (2, 4)]
    assert storage == inverse == [0, 1, 2, 3]
    single, order, inverse = ep_slice_expert_classes(
        scheme["expert_classes"], scheme["expert_ids"], {7: 0, 5: 1, 3: 2, 1: 3})
    assert len(single) == 1 and order == inverse == [3, 2, 1, 0]
    for bad in (mapping[None], mapping.float(), mapping[:-1], mapping.clamp_max(2),
                mapping.clamp_min(0), mapping + 1, mapping - 1, mapping.masked_fill(mapping == 3, -1)):
        with pytest.raises(ValueError, match="expert_map"):
            ep_map_from_layer(bad, 8, 4, 1, 2)
    with pytest.raises(ValueError, match="ep_size"):
        ep_map_from_layer(None, 7, 4, 0, 2)


def test_reordered_single_class_prices_the_rdna_inverse():
    scheme, _ = checkpoint("nvfp4")
    layouts = [dict(expert=e, group=group, projection=name, rows=rows, cols=cols, rates=(8,) * cols,
                    window_bits=14, table_sha256="0" * 64)
               for e in range(EXPERTS) for group, _, _, name, rows, cols in ROLES]
    fields = dict(backend="gfx1201", ep_size=2, expert_classes=[dict(scheme["expert_classes"][-1], start=0)],
                  native_library=routed_native_library(scheme["family"], scheme, "experts"))
    units, stack = routed_stack_resident_bytes(scheme["family"], EXPERTS, layouts, **fields)
    assert units > 0 and stack == 0
    mapping = torch.tensor([3, 2, 1, 0, -1, -1, -1, -1], dtype=torch.int32)
    assert routed_stack_resident_bytes(scheme["family"], EXPERTS, layouts, expert_map=mapping, **fields) == (
        units, mapping[:4].nbytes)


@pytest.mark.parametrize("kind", FAMILIES)
def test_rank_price_matches_held_storage(kind):
    scheme, wires = checkpoint(kind)
    family = scheme["family"]
    fields = dict(native_library=routed_native_library(family, scheme, "experts"),
                  expert_classes=scheme["expert_classes"], activation_contract=scheme.get("activation_contract"))
    layouts = []
    for slot in range(EXPERTS):
        for group, _, shard, name, rows, cols in ROLES:
            wire, = parse_compact_expert(wires[slot, shard], device="cpu")
            meta = wire.metadata
            layouts.append(dict(expert=slot, group=group, projection=name, rows=rows, cols=cols,
                                rates=tuple(meta.rates), window_bits=meta.manifest.window_bits,
                                table_sha256=served_table_sha256(meta)))

    def price(**kwargs):
        return routed_stack_resident_bytes(family, EXPERTS, layouts, **fields, **kwargs)

    assert price(ep_size=1) == price()
    with pytest.raises(ValueError, match="ep_rank"):
        price(ep_size=2, ep_rank=2)
    n = EXPERTS // 2
    for rank in (0, 1):
        # The default price splits storage in half. An explicit map selects those same experts by global ID.
        owned = scheme["expert_ids"][n * rank:n * (rank + 1)]
        mapping = torch.full((EXPERTS,), -1, dtype=torch.int32)
        mapping[owned] = torch.arange(n, dtype=torch.int32)
        method, layer = build(kind, rank=rank, placement=mapping)
        load(kind, method, layer, owned)
        by_map = price(ep_size=2, ep_rank=rank, expert_ids=scheme["expert_ids"], expert_map=mapping)
        assert price(ep_size=2, ep_rank=rank) == by_map
        assert sum(by_map) == resident_storage_bytes(method.resident_tensors(layer))
    for size in (2, 4, 8):
        for rank in range(size):
            n = EXPERTS // size
            method, layer = build(kind, size, rank)
            load(kind, method, layer, range(rank * n, (rank + 1) * n))
            assert sum(price(ep_size=size, ep_rank=rank, expert_ids=scheme["expert_ids"])) == (
                resident_storage_bytes(method.resident_tensors(layer)))


@pytest.mark.parametrize("kind", ["nvfp4", NVFP4_T2])
@pytest.mark.parametrize("mixed_rates", [False, True])
def test_per_class_scale_rank_bytes(monkeypatch, kind, mixed_rates):
    from tessera.export_serving import _e2m1_stack_resident_bytes
    from tessera.serving import rdna_target

    base, _ = checkpoint(kind)
    ks = [(256, 16), (64, 128), (16, 256)]
    if not mixed_rates:
        ks.reverse()
    classes, layouts, wires = [], [], {}
    scheme = dict(base, expert_ids=list(range(EXPERTS)), groups={}, expert_classes=classes)
    for (start, end), (gate, down), q in zip(((0, 4), (4, 6), (6, 8)), ks, (256, 512, 768)):
        rate = q if mixed_rates else 512
        classes.append(dict(start=start, end=end, q256={"w13": [rate, rate], "w2": [rate]},
                            scale_group_k={"w13": [gate, gate], "w2": [down]}))
        for slot in range(start, end):
            for group, _, shard, name, rows, cols in ROLES:
                k = down if group == "w2" else gate
                blob = window_blob(rate, rows=rows, cols=cols, name=unit_id(slot, shard), seed=slot, half=k)
                wires[slot, shard] = pack_fused([(name, rows, blob)])
                wire, = parse_compact_expert(wires[slot, shard], device="cpu")
                meta = wire.metadata
                layouts.append(dict(expert=slot, group=group, projection=name, rows=rows, cols=cols,
                                    half=k, rates=tuple(meta.rates), window_bits=meta.manifest.window_bits,
                                    table_sha256=served_table_sha256(meta)))
    for group, desc in base["groups"].items():
        stride = max(len(w) for (_, s), w in wires.items() if (s == "w2") == (group == "w2"))
        rates = [c["q256"][group] for c in classes for _ in range(c["start"], c["end"])]
        scheme["groups"][group] = dict(desc, q256=rates if mixed_rates else 512, wire_stride=stride)
    monkeypatch.setitem(globals(), "checkpoint", lambda _: (scheme, wires))
    for ep, rank, tp in [(1, 0, 1), (2, 0, 1), (2, 1, 1)] + ([(1, 0, 2)] if kind == "nvfp4" else []):
        method, layer = build(kind, ep, rank, tp)
        n = EXPERTS // ep
        owned = range(rank * n, (rank + 1) * n)
        load(kind, method, layer, owned)
        owner = layer.tessera_routed_fused
        local = [c for c in classes if c["start"] in owned]
        assert len(owner.classes) == len(local)
        shifts = {16: 0, 64: 2, 128: 3, 256: 4}
        for view, desc in zip(owner.classes, local):
            k = desc["scale_group_k"]
            assert (view.scale_shift_gate_up, view.scale_shift_down) == (
                shifts[k["w13"][0]], shifts[k["w2"][0]])
        for part, group in (("gate", "w13"), ("up", "w13"), ("down", "w2")):
            bundle = getattr(owner, part)
            offset = 0
            for view, desc in zip(owner.classes, local):
                width = HIDDEN * INTERMEDIATE // tp // (2 * desc["scale_group_k"][group][0])
                plane = getattr(view, part).plane
                assert plane.shape == (view.end - view.start, width)
                assert plane.data_ptr() == bundle.scale_plane_all.data_ptr() + offset
                offset += plane.numel()
            assert bundle.scale_plane_all.numel() == offset
            assert bundle.scale_plane_all.ndim == (2 if len(local) == 1 else 1)
        price = sum(_e2m1_stack_resident_bytes(EXPERTS, layouts, expert_classes=classes,
                    ep_size=ep, ep_rank=rank, tp_size=tp, activation_contract=scheme.get("activation_contract")))
        assert price == resident_storage_bytes(method.resident_tensors(layer))
        assert price == owner.resident_bytes() + (4 * n if len(local) > 1 else 0)
    method, _ = build(kind, 1)
    with monkeypatch.context() as patch:
        patch.setattr(rdna_target, "is_rdna_device", lambda _: True)
        with pytest.raises(GrammarError, match="RDNA.*one expert class"):
            method._intake.take("w13", 0, 0, wires[0, "w1"], "cpu")
    bad = window_blob(classes[0]["q256"]["w2"][0], rows=HIDDEN, cols=INTERMEDIATE,
                      name=unit_id(0, "w2"), half=32)
    with pytest.raises(ValueError, match="scale_group_k"):
        method._intake.take("w2", 0, 0, pack_fused([("down_proj", HIDDEN, bad)]), "cpu")
    if kind == "nvfp4":
        scheme["groups"]["w13"].update(rows=1536, roles=[["gate_proj", 768], ["up_proj", 768]])
        scheme["groups"]["w2"].update(columns=768)
        method, layer = make_method(kind, 1, tp=2)
        with pytest.raises(ValueError, match="scale_group_k.*384"):
            method.create_weights(layer, EXPERTS, HIDDEN, 384, torch.bfloat16)
