"""Load WINDOW checkpoints and compare eager and replayed output on GB10."""
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file

from tessera import export_serving as export
from tessera.metadata import NVFP4_T2
from tessera.shared_alphabet import checkpoint_tables
from tessera.serving import nvfp4_moe_route as route, nvfp4_route as dense, telemetry
from tessera.serving.lane import build_tessera_method
from tessera.serving.scheme import MODE_RESIDENT, TESSERA_NVFP4
from export_serving_support import activation_checkpoint
from serving_nvfp4_moe_route_support import EXPERTS, HIDDEN, INTER, PARTS, SHARDS, _layer, _load_wires, _stack
from window_nvfp4_serving_support import (
    _install_vllm_stubs, _register_runtime_fp4_op, _scheme, compare_forwards,
    install_moe_protocol, residency, weight_bytes,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
                                reason="WINDOW NVFP4 serving requires sm_121")


@pytest.mark.parametrize("roles,tp", [([("weight", 128)], 1),
                                      ([("gate_proj", 128), ("up_proj", 128)], 1),
                                      ([("gate_proj", 128), ("up_proj", 128)], 2)])
def test_t2_dense_serving_bytes_and_replay(monkeypatch, roles, tp):
    from tessera import routed_fused_e2m1 as window
    from tessera.compact_prep import parse_compact_wire, prepare_window_lut_compact
    from tessera.fused import pack_fused
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    from window_lut_reference import window_blob

    _register_runtime_fp4_op()
    _install_vllm_stubs(monkeypatch)
    cols = 512
    members = [(name, rows, window_blob(896, rows=rows, seed=i, global_scale=2. ** i, name=name))
               for i, (name, rows) in enumerate(roles)]
    blob = pack_fused(members)
    rows = sum(n for _, n in roles)
    sizes = [n // tp for _, n in roles]
    scheme = _scheme(rows, cols, roles, wire_bytes=len(blob))
    units = [prepare_window_lut_compact(parse_compact_wire(b, device="cuda"), device="cuda")
             for _, _, b in members]
    layouts = [dict(rows=n, cols=cols, rates=[7] * cols, arity=2, half=16,
                    window_bits=14, tile_rows=512) for n in sizes]
    measured, weight_tables = [], []
    for operator in (dense.ACTIVATION_CONTRACT, NVFP4_T2):
        t2 = operator == NVFP4_T2
        method = build_tessera_method(dict(scheme, activation_contract=operator), "projection", MODE_RESIDENT)
        layer = torch.nn.Module()
        layer.tp_size, layer.tp_rank = tp, tp - 1
        method.create_weights(layer, cols, sizes, cols, rows, torch.bfloat16)
        layer.wire_bytes.data.copy_(torch.frombuffer(bytearray(blob), dtype=torch.uint8))
        if not t2:
            layer.trellis_input_global_scale.data.fill_(4.)
        layer.cuda()
        method.process_weights_after_loading(layer)
        price = dense_resident_bytes_resident_mode(TESSERA_NVFP4, sum(sizes), cols, native_roles=layouts,
                                                   activation_contract=operator)
        measured.append(residency(method, layer, price))
        weight_tables.append(weight_bytes(method, layer, {"gs"}))
        refs = window.prepare_dense_roles(units, None if t2 else 4., two_term_act=t2)
        forward = window.dense_forward_t2 if t2 else window.dense_forward

        def reference(x):  # each role at the split its served rank-local launch takes (tessera#2749)
            products = [forward(role, x, k_split=window.dense_k_split(x.shape[0], served))[:, n * (tp - 1):n * tp]
                        for role, n, served in zip(refs, sizes, layer.tessera_a4_roles)]
            return torch.cat(products, dim=-1)

        pair = (("tessera::fused_window_dense_e2m1_t2", "native_fused_window_dense_e2m1_t2") if t2 else
                (dense.GEMM_SYMBOL, telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1))
        digest = compare_forwards(layer, operator, pair, cols, lambda x: method.apply(layer, x), reference)
        run = torch.compile(method.apply, backend="eager", fullgraph=True, dynamic=True)
        for m in (3, 7):
            x = torch.randn(m, cols, generator=torch.Generator().manual_seed(m)).bfloat16().cuda()
            compiled = run(layer, x)
            assert torch.equal(compiled, method.apply(layer, x))
            assert torch.equal(compiled, reference(x))
        print(f"dense roles={len(roles)} tp={tp} {operator} resident={measured[-1]} weights={weight_tables[-1]} output_sha256={digest}")
    assert weight_tables[0] == weight_tables[1] == measured[1]
    assert measured[0] - measured[1] == 4

    from tessera.serving import nvfp4_quant
    quantize = nvfp4_quant.quantize_nvfp4_multi_term_cuda
    calls = []

    def high_only(x, terms):
        calls.append(terms)
        q, sf, scales = quantize(x, terms)
        q[1].zero_()
        return q, sf, scales

    x = torch.randn(5, cols, generator=torch.Generator().manual_seed(2229)).bfloat16().cuda()
    expected = reference(x)
    monkeypatch.setattr(nvfp4_quant, "quantize_nvfp4_multi_term_cuda", high_only)
    changed = method.apply(layer, x)
    assert calls == [2]
    assert (changed != expected).any(dim=1).all()


def test_t2_routed_serving_bytes_and_replay(monkeypatch):
    from tessera import routed_fused_e2m1 as window
    from tessera.export_serving import routed_stack_resident_bytes

    _register_runtime_fp4_op()
    install_moe_protocol(monkeypatch)
    wires, scheme, _ = _stack()
    from tessera.compact_prep import parse_compact_expert
    from tessera.unit_codec import served_table_sha256

    layouts = [dict(rows=INTER, cols=HIDDEN, rates=[7] * HIDDEN, window_bits=14, expert=expert,
                    projection=part, group="w2" if part == "down_proj" else "w13",
                    table_sha256=served_table_sha256(
                        parse_compact_expert(wires[expert, shard], device="cpu")[0].metadata))
               for expert in range(EXPERTS) for shard, part in zip(SHARDS, PARTS)]
    measured, weight_tables = [], []
    for operator in (route.ACTIVATION_CONTRACT, NVFP4_T2):
        t2 = operator == NVFP4_T2
        layer = _layer()
        layer.moe_config.experts_per_token = 1
        layer.moe_config.dp_size = layer.moe_config.pcp_size = 1
        layer.moe_config.is_sequence_parallel = False
        method = route.build_tessera_nvfp4_moe_method(
            dict(scheme, activation_contract=operator), "model.mlp.experts", MODE_RESIDENT, layer)
        with torch.device("cuda"):
            method.create_weights(layer, EXPERTS, HIDDEN, INTER, torch.bfloat16)
        _load_wires(method, layer, wires)
        if not t2:
            for expert in range(EXPERTS):
                for shard in SHARDS:
                    p = layer.w2_input_global_scale if shard == "w2" else layer.w13_input_global_scale
                    p.weight_loader(p, torch.tensor([4.]), "input_global_scale", shard, expert)
        method.process_weights_after_loading(layer)
        price = sum(routed_stack_resident_bytes(route.TESSERA_NVFP4, EXPERTS, layouts,
                                                expert_classes=scheme["expert_classes"], native_library=None,
                                                activation_contract=operator))
        measured.append(residency(method, layer, price))
        weight_tables.append(weight_bytes(method, layer, {"gs13", "gs2", "ratio_gate", "ratio_up", "ratio_down"}))
        if not t2:
            weights = layer.tessera_routed_fused
        scales = {} if t2 else dict(gs13=4., gs2=4.)
        reference = window.FusedRoutedE2M1MoE.from_bundles(weights.gate, weights.up, weights.down,
                                                           two_term_act=t2, **scales)
        pair = (("tessera::routed_fused_window_e2m1_t2", "native_routed_fused_window_e2m1_t2") if t2 else
                (route.GEMM_SYMBOL, route.DECODER_NATIVE_ROUTED_FUSED_WINDOW_E2M1))
        assert layer.tessera_routed_fused.launch_pair == pair
        for balanced in (False, True):
            ids = torch.arange(64, device="cuda").reshape(-1, 1) % EXPERTS
            if not balanced:
                ids.zero_()
            rw = torch.linspace(.5, 1., 64, device="cuda")[:, None]

            def run(x):
                return method.apply(layer, x, rw[:len(x)], ids[:len(x)], None, None)

            def direct(x):
                return reference(x, ids[:len(x)], rw[:len(x)], swiglu_limit=layer.swiglu_limit)

            digest = compare_forwards(layer, operator, pair, HIDDEN, run, direct)
            print(f"routed balanced={balanced} {operator} resident={measured[-1]} weights={weight_tables[-1]} output_sha256={digest}")
    assert weight_tables[0] == weight_tables[1] == measured[1]
    assert measured[0] - measured[1] == 12 * EXPERTS + 8

    quantize = window.quantize_t2
    x = torch.randn(9, HIDDEN, generator=torch.Generator().manual_seed(2229)).bfloat16().cuda()
    expected = direct(x)
    from types import SimpleNamespace
    from vllm import envs, forward_context

    padding = torch.arange(len(x), device=x.device) % 2 == 0
    with monkeypatch.context() as patch:
        patch.setattr(forward_context, "_forward_context", SimpleNamespace(is_padding=padding))
        patch.setattr(envs, "VLLM_MOE_SKIP_PADDING", False)
        padding.fill_(True)
        served = run(x)
        assert torch.equal(served, expected), "stale is_padding changed active WINDOW rows"
        patch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
        padding[1::2] = False
        served = run(x)
        assert torch.equal(served[~padding], expected[~padding])
        assert served[padding].count_nonzero() == 0, "padded expert rows contributed to the output"
        capture_input = x.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = run(capture_input)
        padding.logical_not_()
        capture_input.masked_fill_(padding[:, None], torch.nan)
        graph.replay()
        assert torch.equal(replay[~padding], expected[~padding])
        assert replay[padding].count_nonzero() == 0
        for invalid in (padding[:1], padding[:-1], padding[:, None], padding.int(),
                        padding.cpu(), padding.repeat_interleave(2)[::2], True):
            patch.setattr(forward_context._forward_context, "is_padding", invalid)
            with pytest.raises(ValueError, match="is_padding"):
                run(x)
    for stage in (0, 1):
        calls = []

        def mute_stage(activation):
            q, sf, scales = quantize(activation)
            if len(calls) == stage:
                q[1].zero_()
            calls.append(activation.dtype)
            return q, sf, scales

        monkeypatch.setattr(window, "quantize_t2", mute_stage)
        changed = run(x)
        assert calls == [torch.bfloat16, torch.bfloat16]
        assert (changed != expected).any(dim=1).all()


@pytest.mark.parametrize("routed", [False, True], ids=["dense", "routed"])
def test_written_t2_checkpoint_serves_at_manifest_price(tmp_path, monkeypatch, routed):
    from types import SimpleNamespace

    module, out = activation_checkpoint(tmp_path, monkeypatch, "E2M1x2", 896, NVFP4_T2, routed, True)
    export.main()
    monkeypatch.setattr(route if routed else dense, "checkpoint_shared_tables", lambda: checkpoint_tables(out))
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "tessera_activation_v1"
    group, = config["config_groups"].values()
    scheme = group["scheme"]
    assert group["targets"] == [module] and scheme["activation_contract"] == NVFP4_T2
    tensors = load_file(str(out / "model.safetensors"))
    record = json.loads((out / "tessera_serving_manifest.json").read_text())["modules"][module]
    layer = torch.nn.Module()
    x = torch.randn(5, 256, generator=torch.Generator().manual_seed(2229)).cuda().bfloat16()
    if routed:
        install_moe_protocol(monkeypatch)
        layer.moe_config = SimpleNamespace(is_act_and_mul=True, experts_per_token=1,
                                           moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0))
        layer.expert_map, layer.activation = None, "silu"
        method = route.build_tessera_nvfp4_moe_method(scheme, module, "resident", layer)
        with torch.device("cuda"):
            method.create_weights(layer, 1, 256, 256, torch.bfloat16)
        for shard in ("w1", "w3", "w2"):
            anchor = layer.w2_wire if shard == "w2" else layer.w13_wire
            name = f"{module}.0.{shard}.wire"
            anchor.weight_loader(anchor, tensors.pop(name), name, shard, 0)
        method.process_weights_after_loading(layer)
        ids = torch.zeros(len(x), 1, dtype=torch.int32, device=x.device)
        y = method.apply(layer, x, torch.ones_like(ids, dtype=torch.float32), ids, None, None)
    else:
        from vllm.model_executor import parameter
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader

        layer.tp_size, layer.tp_rank = 1, 0
        monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: layer.tp_rank)
        monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: layer.tp_size)
        method = dense.build_tessera_nvfp4_method(scheme, module, "resident")
        with torch.device("cuda"):
            method.create_weights(layer, 256, [256], 256, 256, torch.bfloat16,
                                  weight_loader=default_weight_loader)
        layer.wire_bytes.weight_loader(layer.wire_bytes, tensors.pop(f"{module}.wire_bytes"))
        method.process_weights_after_loading(layer)
        y = method.apply(layer, x)
    assert tensors == {}
    assert y.shape == x.shape and y.isfinite().all() and y.count_nonzero()
    assert telemetry.read_route(layer)["contract"] == NVFP4_T2
    count = residency(method, layer, record["resident_bytes_resident_mode"])
    print(f"written {module} resident={count} bytes")
