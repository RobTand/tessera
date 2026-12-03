"""Load two-term routes on CPU with the inspected ShortConv profile protocol."""
import hashlib
import sys
from types import SimpleNamespace

import pytest
import torch

from tessera import compact_prep
from tessera.metadata import FP8_T2, NVFP4_T2
from tessera.routed_fused_e2m1 import FusedRoutedE2M1MoE
from tessera.serving import backend, fp8_route, native_ops, nvfp4_moe_route, nvfp4_quant, nvfp4_route
from tessera.serving import moe_route, short_conv_profile
import serving_fp8_route_support as fp8
import serving_nvfp4_moe_route_support as moe
import window_nvfp4_serving_support as nvfp4
from window_lut_reference import prepare_reference


@pytest.fixture
def short_conv(monkeypatch, tmp_path):
    class ShortConv:
        def forward_cuda(self, hidden_states, output):
            if hidden_states is not None:
                return hidden_states
            output[0] = 4

    name = "vllm.model_executor.layers.mamba.short_conv"
    path = tmp_path / "short_conv.py"
    path.write_bytes(b"inspected ShortConv fixture")
    module = SimpleNamespace(__file__=str(path), ShortConv=ShortConv)
    monkeypatch.setitem(sys.modules, name, module)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(short_conv_profile, "_DIGEST", pin)
    conv = ShortConv()
    context = {"conv": conv, "alias": conv, "other": object()}
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(get_current_vllm_config_or_none=lambda: config))
    return conv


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


def load_experts(monkeypatch, route, two_term):
    nvfp4.install_moe_protocol(monkeypatch)
    monkeypatch.setattr(backend, "require_platform_backs", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if route is moe_route:
        from tessera import regdirect_op
        from serving_moe_route_support import _stack_scheme
        from serving_moe_selected_support import _layer

        layer = _layer()
        scheme = _stack_scheme(2, 128, 256, 1024, 4096, 4096)
        if two_term:
            scheme.update(activation_contract=FP8_T2, native_library="tessera_regdirect_routed")
        monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "sm_121")
        owner = SimpleNamespace(launch_pair=("symbol", "decoder"), device=torch.device("cpu"))
        prepared = SimpleNamespace(adapter=lambda: owner, native_owner=lambda: owner, device=owner.device)
        monkeypatch.setattr(moe_route._RankLocalPackedIntake, "finish", lambda *a: prepared)
        monkeypatch.setattr(regdirect_op, "ResidentRegDirect", lambda *a: owner, raising=False)
        method = route.build_tessera_moe_method(scheme, "experts", "resident", layer)
        method.create_weights(layer, 2, 128, 256, torch.bfloat16)
        method.process_weights_after_loading(layer)
        return
    monkeypatch.setattr(native_ops, "require_window_nvfp4_t2_device", lambda *_: None)
    monkeypatch.setattr(compact_prep, "prepare_window_lut_compact", prepare_reference)
    monkeypatch.setattr(FusedRoutedE2M1MoE, "from_bundles",
                        lambda *a, **kw: SimpleNamespace(launch_pair=("symbol", "decoder")))
    wires, scheme, _ = moe._stack()
    if two_term:
        scheme["activation_contract"] = NVFP4_T2
    layer = moe._layer()
    method = nvfp4_moe_route.build_tessera_nvfp4_moe_method(scheme, "experts", "resident", layer)
    method.create_weights(layer, moe.EXPERTS, moe.HIDDEN, moe.INTER, torch.bfloat16)
    moe._load_wires(method, layer, wires)
    if not two_term:
        layer.w13_input_global_scale.data.fill_(1)
        layer.w2_input_global_scale.data.fill_(1)
    method.process_weights_after_loading(layer)


@pytest.mark.parametrize("route", [nvfp4_route, fp8_route, nvfp4_moe_route, moe_route],
                         ids=["nvfp4", "fp8", "nvfp4_moe", "fp8_moe"])
@pytest.mark.parametrize("two_term", [False, True], ids=["T1", "T2"])
def test_load_short_conv(monkeypatch, short_conv, route, two_term):
    if route in (nvfp4_moe_route, moe_route):
        load_experts(monkeypatch, route, two_term)
    else:
        load_dense(monkeypatch, route, two_term)
    states, output = torch.tensor([1., 2.]), torch.full((2,), float("nan"))
    assert short_conv.forward_cuda(states, output) is states
    if not two_term:
        assert "forward_cuda" not in vars(short_conv) and output.isnan().all()
        return
    assert torch.equal(output, states), "ShortConv left the profile output unwritten"
    installed = short_conv.forward_cuda
    short_conv_profile.install_short_conv_profile_output()
    assert short_conv.forward_cuda is installed
    assert installed.__wrapped__.__self__ is short_conv
    assert installed(None, output) is None
    assert output.tolist() == [4., 2.]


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
