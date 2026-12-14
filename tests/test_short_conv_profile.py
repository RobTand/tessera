"""Load two-term routes on CPU with the inspected ShortConv profile protocol."""
import sys
from types import SimpleNamespace

import pytest
import torch

from _short_conv import assert_profile_output, short_conv
from tessera.metadata import FP8_T2, NVFP4_T2
from tessera.serving import backend, fp8_route, native_ops, nvfp4_quant, nvfp4_route
from tessera.serving import moe_route, short_conv_profile, tied_vocab
import serving_fp8_route_support as fp8
import window_nvfp4_serving_support as nvfp4


def load_dense(monkeypatch, route, two_term):
    fp8._install_vllm_stubs(monkeypatch)
    layer = fp8._Layer()
    monkeypatch.setattr(route, "parse_compact_blob_for_scheme", lambda *a, **kw: [])
    if route is fp8_route:
        scheme = fp8._scheme(**({"activation_contract": FP8_T2} if two_term else {}))
        method = route.build_tessera_fp8_method(scheme, "dense", "resident")
        pair = route.DENSE_FUSED_T2_LAUNCH if two_term else route.DENSE_LAUNCH
        prepared = SimpleNamespace(launch_pair=pair, symbol=pair[0], decoder=pair[1], decoded=None,
                                   lane="resident", lane_reason=None, role_names=["weight"],
                                   row_scale=lambda: torch.ones(256))
        monkeypatch.setattr(route, "prepare_dense_native_module", lambda *a, **kw: prepared)
        monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *_: None)
    else:
        scheme = nvfp4._scheme(**({"activation_contract": NVFP4_T2} if two_term else {}))
        method = route.build_tessera_nvfp4_method(scheme, "dense", "resident")
        monkeypatch.setattr(route, "prepare_dense_roles", lambda *a, **kw: ())
        monkeypatch.setattr(native_ops, "require_window_nvfp4_t2_device", lambda *_: None)
        monkeypatch.setattr(native_ops, "require_native_fp4_quant", lambda *_: None)
        monkeypatch.setattr(nvfp4_quant, "extension", lambda *_: None)
    method.create_weights(layer, 1024, [256], 1024, 256, torch.bfloat16)
    if route is nvfp4_route and not two_term:
        layer.trellis_input_global_scale.data.fill_(1)
    method.process_weights_after_loading(layer)


def load_fp8_experts(monkeypatch, two_term):
    from tessera import regdirect_op
    from serving_moe_route_support import _stack_scheme
    from serving_moe_selected_support import _layer

    nvfp4.install_moe_protocol(monkeypatch)
    monkeypatch.setattr(backend, "require_platform_backs", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layer = _layer()
    layer.global_num_experts = 2
    scheme = _stack_scheme(2, 128, 256, 1024, 4096, 4096)
    if two_term:
        scheme.update(activation_contract=FP8_T2, native_library="tessera_regdirect_routed")
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "sm_121")
    owner = SimpleNamespace(launch_pair=("symbol", "decoder"), device=torch.device("cpu"))
    prepared = SimpleNamespace(adapter=lambda: owner, native_owner=lambda: owner, device=owner.device)
    monkeypatch.setattr(moe_route._RankLocalPackedIntake, "finish", lambda *a: prepared)
    monkeypatch.setattr(regdirect_op, "ResidentRegDirect", lambda *a: owner, raising=False)
    method = moe_route.build_tessera_moe_method(scheme, "experts", "resident", layer)
    method.create_weights(layer, 2, 128, 256, torch.bfloat16)
    method.process_weights_after_loading(layer)


@pytest.mark.parametrize("route", [nvfp4_route, fp8_route, moe_route],
                         ids=["nvfp4", "fp8", "fp8_moe"])
@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_load_short_conv(monkeypatch, short_conv, route, two_term):
    if route is moe_route:
        load_fp8_experts(monkeypatch, two_term)
    else:
        load_dense(monkeypatch, route, two_term)
    assert_profile_output(short_conv, two_term)


@pytest.mark.parametrize(("contract", "grid", "wrapped"), [
    ("bf16_unquantized", "BF16", False),
    ("fp8_per_token_dynamic", "E4M3", False),
    ("e2m1_group16_ue4m3_static", "E2M1x2", False),
    ("e4m3_per_row_unfloored", "E4M3", True),
    ("e4m3_per_row_unfloored_t2", "E4M3", True),
])
def test_tied_vocab_short_conv(monkeypatch, short_conv, contract, grid, wrapped):
    class Embed(torch.nn.Module):
        num_embeddings = org_vocab_size = num_embeddings_padded = num_embeddings_per_partition = 64
        tp_size, tp_rank, embedding_dim = 1, 0, 16
        shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=64)

    class Head(Embed):
        pass

    layers = "vllm.model_executor.layers."
    monkeypatch.setitem(sys.modules, layers + "quantization.base_config", SimpleNamespace(QuantizeMethodBase=object))
    monkeypatch.setitem(sys.modules, layers + "vocab_parallel_embedding",
                        SimpleNamespace(ParallelLMHead=Head, VocabParallelEmbedding=Embed))
    keys = ["model.embed_tokens.wire_bytes"]
    if grid == "E2M1x2":
        keys.append("model.embed_tokens.trellis_input_global_scale")
    monkeypatch.setattr(tied_vocab, "source_inventory", lambda _: keys)
    monkeypatch.setattr(tied_vocab, "prepare_tied_vocab",
                        lambda *args, shared_tables=None: SimpleNamespace(named_tensors=lambda: ()))
    model = SimpleNamespace(model=".", hf_text_config=SimpleNamespace(vocab_size=64, hidden_size=16))
    scheme = dict(rows=64, columns=16, grid=grid, wire_bytes=1, activation_contract=contract)
    head, embed = Head(), Embed()
    method = tied_vocab.build_tied_method(scheme, head, model)
    method.create_weights(head, 16, [64], 16, 64, torch.bfloat16, torch.Tensor.copy_)
    embed.weight = torch.nn.Parameter(torch.empty(64, 16, dtype=torch.bfloat16))
    method.tie_weights(head, embed)
    for param in embed.parameters():
        param.weight_loader(param, torch.ones_like(param))
    method.process_weights_after_loading(embed)
    assert_profile_output(short_conv, wrapped)


@pytest.mark.parametrize("change", ["source", "signature"])
def test_uninspected_short_conv(monkeypatch, tmp_path, short_conv, change, caplog):
    if change == "source":
        (tmp_path / "short_conv.py").write_bytes(b"changed")
    else:
        monkeypatch.setattr(type(short_conv), "forward_cuda", lambda self, hidden_states: hidden_states)
    with caplog.at_level("INFO"):
        short_conv_profile.install_short_conv_profile_output()
    assert "forward_cuda" not in vars(short_conv)
    assert "ShortConv profile output declined" in caplog.text
