"""Exercise the stock weight-conversion boundary and the served operation."""
from types import SimpleNamespace

import pytest
import torch


def test_entry_point_installs_stock_t2():
    import ast
    import inspect
    from tessera import serving
    from tessera.serving import stock_nvfp4_t2

    body = ast.parse(inspect.getsource(serving.register)).body[0].body
    # Both import and call must be unconditional.
    names = [a.asname or a.name for node in body if isinstance(node, ast.ImportFrom)
             and node.module == "stock_nvfp4_t2" for a in node.names if a.name == "install"]
    assert any(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and getattr(node.value.func, "id", None) in names for node in body)
    assert callable(stock_nvfp4_t2.install)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA stock weight storage")
@pytest.mark.parametrize("change", ["eligible", "tp", "ep", "activation", "swiglu", "router", "shared",
                                    "storage", "strides", "negative", "geometry", "globals", "arch"])
def test_stock_conversion_decision(change, monkeypatch):
    from tessera.serving import stock_nvfp4_t2 as adapter

    def plane(*shape, dtype):
        return torch.ones(shape, device="cuda", dtype=dtype)
    layer = SimpleNamespace(layer_name="experts", activation="silu", apply_router_weight_on_input=False,
                            expert_map_manager=SimpleNamespace(num_fused_shared_experts=0))
    for prefix, rows, width in (("w13", 128, 64), ("w2", 64, 64)):
        setattr(layer, prefix + "_weight_packed", plane(2, rows, width // 2, dtype=torch.uint8))
        setattr(layer, prefix + "_weight_scale", plane(2, rows, width // 16, dtype=torch.float8_e4m3fn))
    layer.w13_weight_global_scale = plane(2, 2, dtype=torch.float32)
    layer.w2_weight_global_scale = plane(2, dtype=torch.float32)
    moe = SimpleNamespace(in_dtype=torch.bfloat16, is_act_and_mul=True, tp_size=1, ep_size=1, dp_size=1,
                          pcp_size=1, sp_size=1, use_ep=False, has_bias=False, is_lora_enabled=False,
                          num_local_experts=2, num_logical_experts=2, num_experts=2, experts_per_token=2,
                          hidden_dim=64, intermediate_size_per_partition=64)
    method = SimpleNamespace(use_a16=False, group_size=16, moe=moe)
    runner = SimpleNamespace(routed_experts=layer, shared_experts=None)
    if change == "tp": moe.tp_size = 2
    if change == "ep": moe.ep_size = 2
    if change == "activation": layer.activation = "relu"
    if change == "swiglu": layer.swiglu_alpha = 1.5
    if change == "router": layer.apply_router_weight_on_input = True
    if change == "shared": runner.shared_experts = object()
    if change == "storage":
        layer.w2_weight_packed = plane(4097, dtype=torch.uint8)[1:].view(2, 64, 32)
    if change == "strides": layer.w13_weight_packed = layer.w13_weight_packed.transpose(0, 1)
    if change == "negative": layer.w2_weight_scale = torch._neg_view(layer.w2_weight_scale)
    if change == "geometry": moe.hidden_dim = 128
    if change == "globals": layer.w13_weight_global_scale[1, 1] = 2
    if change == "arch": monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    packed = layer.w13_weight_packed
    binding = adapter.prepare(method, layer, runner)
    assert layer.w13_weight_packed is packed
    if change == "eligible":
        assert binding.w13[0].data_ptr() == packed.data_ptr()
        assert binding.w13[1].data_ptr() == layer.w13_weight_scale.data_ptr()
        assert binding.launch_identity() == dict(symbol="tessera::stock_nvfp4_routed_moe_t2",
                                                  decoder="stock_nvfp4_multi_term_t2", num_terms=2,
                                                  activation_contract="e2m1_group16_ue4m3_dynamic_t2")
    else:
        assert binding is None
