"""Load checkpoint-selected FP8 terms and measure all resident allocations."""
import hashlib
import json
import sys

import fused_bound as fb
import pytest
import torch
from safetensors.torch import load_file, save_file

from tessera import export_serving as export, routed_fused as rf
from tessera.fused import parse_fused
from tessera.metadata import FP8_T2
from tessera.two_term_fp8 import quantize_e4m3_two_term
from tessera.unit_artifact import parse_unit_metadata
from tessera.serving import e4m3_prefill, flags, fp8_route, native_ops, telemetry
from tessera.serving.residency import resident_storage_bytes
from tessera.serving_parts import dense_resident_bytes_resident_mode
from export_serving_support import activation_checkpoint
from serving_fp8_route_support import _Layer, _encode_module, _install_vllm_stubs, _scheme

def require_cuda():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("dense WINDOW FP8 requires NVIDIA CUDA")


def load_layer(scheme, blob, tp):
    cols = scheme["columns"]
    method = fp8_route.build_tessera_fp8_method(scheme, "projection", "resident")
    layer = _Layer()
    layer.tp_size, layer.tp_rank = tp, tp - 1
    sizes = [n // tp for _, n in scheme["roles"]]
    method.create_weights(layer, cols, sizes, cols, scheme["rows"], torch.bfloat16)
    layer.wire_bytes.data.copy_(torch.frombuffer(bytearray(blob), dtype=torch.uint8))
    layer.cuda()
    method.process_weights_after_loading(layer)
    return method, layer


def forbid_t1(*args, **kwargs):
    pytest.fail("two-term serving reached the vLLM one-term quantizer")


def test_refuse_partial_activation_scope(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    scheme = _scheme(activation_contract=FP8_T2)
    with pytest.raises(ValueError, match=FP8_T2 + " requires resident weights"):
        fp8_route.build_tessera_fp8_method(scheme, "projection", "streamed")
    method = fp8_route.build_tessera_fp8_method(scheme, "projection", "resident")
    layer = _Layer()
    layer.tp_size, layer.tp_rank = 2, 1
    with pytest.raises(ValueError, match="full-logical-K"):
        method.create_weights(layer, 512, [256], 1024, 256, torch.bfloat16)


@pytest.mark.parametrize("library", ["e4m3", "e4m3mma"])
@pytest.mark.parametrize("roles,tp", [([("weight", 128)], 1),
                                      ([("gate_proj", 128), ("up_proj", 128)], 1),
                                      ([("gate_proj", 128), ("up_proj", 128)], 2)])
def test_served_roles_replay_and_storage(monkeypatch, library, roles, tp):
    _install_vllm_stubs(monkeypatch)
    monkeypatch.setenv(rf.ENV_E4M3_MMA, "f16" if library == "e4m3" else "e4m3")
    declaration = _scheme(rows=sum(n for _, n in roles), roles=roles, columns=256, activation_contract=FP8_T2)
    method = fp8_route.build_tessera_fp8_method(declaration, "projection", "resident")
    rank = _Layer()
    rank.tp_size, rank.tp_rank = tp, tp - 1
    sizes = [n // tp for _, n in roles]
    method.create_weights(rank, 256, sizes, 256, declaration["rows"], torch.bfloat16)
    assert rank.tessera_rows == sum(sizes) and rank.tessera_activation_contract == FP8_T2
    require_cuda()
    blob, scheme, weight, wscale, _ = _encode_module(roles, cols=256)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", lambda *args: None)
    measured = []
    for operator in (fp8_route.ACTIVATION_CONTRACT, FP8_T2):
        if operator == FP8_T2:
            monkeypatch.setattr(native_ops, "require_native_fp8_quant", forbid_t1)
            monkeypatch.setattr(native_ops, "native_fp8_quant", forbid_t1)
        method, layer = load_layer(dict(scheme, activation_contract=operator), blob, tp)
        native = layer.tessera_native
        held = [*method.resident_tensors(layer), *layer.named_buffers(), *layer.named_parameters()]
        extras = [(name, t) for name, t in held if name.split(".")[-1].startswith("fused_")]
        layouts = [dict(rows=n // tp, cols=256, rates=[4] * 256, tile_rows=512, window_bits=14)
                   for _, n in roles]
        price = dense_resident_bytes_resident_mode(scheme["family"], native.rows, 256,
                                                   native_roles=layouts, activation_contract=operator)
        fused_bytes = resident_storage_bytes(extras)
        assert fused_bytes == len(roles) * ((16420 if library == "e4m3mma" else 32804) + 384)
        assert resident_storage_bytes((name, t) for name, t in held
                                      if not name.split(".")[-1].startswith("fused_")) == price
        total = resident_storage_bytes(held)
        assert total == price + fused_bytes
        measured.append((total, native.packed_bytes()))
        print(library, roles, tp, operator, "manifest", price, "fused", fused_bytes, "resident/packed", measured[-1])
    assert measured[0] == measured[1]
    assert native.lane == "fused"
    with pytest.raises(ValueError, match="two.term"):
        native.attach_decoded(None)
    with pytest.raises(ValueError, match="a_scale"):
        native.apply(torch.zeros(1, 256, device="cuda"), torch.ones(1, device="cuda"))
    for bundle in native.role_bundles:
        assert bundle.quantizer is None
    print("vLLM T1 quantizer registered:", callable(getattr(torch.ops._C, "dynamic_per_token_scaled_fp8_quant", None)))
    direct = [rf.prepare_dense_role(b, two_term=True) for b in native.role_bundles]
    gen = torch.Generator().manual_seed(75)

    def reference(x):
        q, scales = rf.quantize_e4m3_two_term_packed(x, library=library)
        out = x.new_empty((len(x), native.rows))
        if rf.dense_module_launch_enabled():
            rf.dense_forward_roles_t2(direct, q, scales, out)
            return out
        counter = torch.zeros(1, dtype=torch.int32, device=x.device)
        for part, role in zip(out.split([r.rows for r in direct], 1), direct):
            rf.dense_forward_t2(role, q, scales, part, counter)
        return out

    def shard(tensor):
        return torch.cat([part.chunk(tp)[tp - 1] for part in tensor.split([n for _, n in roles])])
    w = shard(weight).cuda().view(torch.float8_e4m3fn).double().T
    ws = shard(wscale).cuda()
    for module_launch in ("0", "1"):
        monkeypatch.setenv(rf.ENV_DENSE_MODULE, module_launch)
        for m in (0, 1, 2, 4, 8, 16, 32, 64, 128):
            x = torch.randn(m, 256, generator=gen).bfloat16().cuda()
            eager = method.apply(layer, x)
            assert torch.equal(eager.view(torch.int16), reference(x).view(torch.int16))
            record = telemetry.read_route(layer)
            assert record["contract"] == FP8_T2
            assert record["symbol"] == "tessera::fused_window_dense_t2"
            assert record["decoder"] == ("native_fused_window_dense_e4m3mma_t2" if library == "e4m3mma"
                                         else "native_fused_window_dense_t2")
            if m == 0:
                continue
            hi, sh, lo, sl = quantize_e4m3_two_term(x)
            h, l = (term.double() @ w for term in (hi, lo))
            high = h.float() * sh[:, None]
            ref = torch.where((sl[:, None] != 0) & (l != 0), torch.addcmul(high, l.float(), sl[:, None]), high) * ws
            sigma = (hi.double().abs() * sh[:, None] + lo.double().abs() * sl[:, None]) @ w.abs() * ws
            error = (fb.gamma(x.shape[1] + rf.dense_split_max(x.shape[1]) + 2, fb.U_ACC) + fb.gamma(4, fb.U32)) * sigma
            assert ((eager.double() - ref).abs() <= error + .5 * fb.bf16_ulp(ref.double().abs() + error)).all()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = method.apply(layer, x)
            x.copy_(torch.randn(m, 256, generator=gen).bfloat16())
            graph.replay()
            assert not torch.equal(replay, eager)
            assert torch.equal(replay.view(torch.int16), reference(x).view(torch.int16))
    original = reference(x)
    quantize = rf.quantize_e4m3_two_term_packed

    def mute(*args, **kwargs):
        q, s = quantize(*args, **kwargs)
        q[1].zero_()
        return q, s

    monkeypatch.setattr(rf, "quantize_e4m3_two_term_packed", mute)
    assert (method.apply(layer, x) != original).any(dim=1).all()


@pytest.mark.parametrize("cause,message", [
    ("disabled", "TESSERA_DENSE_FUSED"), ("geometry", "columns"), ("build", "test compiler failure"),
    ("decode_once", "TESSERA_E4M3_DECODE_ONCE"),
])
def test_refuse_missing_serving_lane(monkeypatch, cause, message):
    _install_vllm_stubs(monkeypatch)
    cols = 64 if cause == "geometry" else 256
    method = fp8_route.build_tessera_fp8_method(_scheme(columns=cols, activation_contract=FP8_T2),
                                               "projection", "resident")
    layer = _Layer()
    method.create_weights(layer, cols, [256], cols, 256, torch.bfloat16)
    assert layer.tessera_activation_contract == FP8_T2
    require_cuda()
    blob, scheme, *_ = _encode_module([("weight", 128)], cols=cols)
    monkeypatch.setattr(native_ops, "require_native_fp8_quant", forbid_t1)
    if cause == "disabled":
        monkeypatch.setenv(rf.ENV_TOGGLE_DENSE, "0")
    elif cause == "build":
        def broken(*args):
            raise RuntimeError("test compiler failure")
        monkeypatch.setattr(rf, "_ext", broken)
    elif cause == "decode_once":
        monkeypatch.setenv(e4m3_prefill.FLAG, "1")
    flags.reset_for_tests(e4m3_prefill.FLAG)
    try:
        with pytest.raises((ValueError, RuntimeError), match=message):
            load_layer(dict(scheme, activation_contract=FP8_T2), blob, 1)
    finally:
        flags.reset_for_tests(e4m3_prefill.FLAG)


def test_mixed_checkpoint_reuses_weight_wire(tmp_path, monkeypatch):
    module, out = activation_checkpoint(tmp_path, monkeypatch, "E4M3", 1024, FP8_T2, False, True)
    other = module.replace("layers.2", "layers.1")
    checkpoint = tmp_path / "model.safetensors"
    tensors = load_file(str(checkpoint))
    tensors[other + ".weight"] = tensors[module + ".weight"].clone()
    save_file(tensors, str(checkpoint))
    plan = tmp_path / "plan.json"
    choices = json.loads(plan.read_text())
    choices[other + ".weight"] = {"grid": "E4M3", "q256": 1024}
    plan.write_text(json.dumps(choices))
    export.main()
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "tessera_activation_v1"
    schemes = {g["targets"][0]: g["scheme"] for g in config["config_groups"].values()}
    assert schemes[module]["activation_contract"] == FP8_T2
    assert schemes[other]["activation_contract"] == fp8_route.ACTIVATION_CONTRACT
    payloads = load_file(str(out / "model.safetensors"))
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())["modules"]
    assert manifest[module]["resident_bytes_resident_mode"] == manifest[other]["resident_bytes_resident_mode"]
    wires = [payloads[name + ".wire_bytes"].numpy().tobytes() for name in (module, other)]
    print("weight wire SHA-256", [hashlib.sha256(w).hexdigest() for w in wires])
    # The outer manifest stores the tensor name. Compare those envelopes for
    # each target across activation choices, and compare the inner weight payloads across targets.
    members = [parse_fused(blob)[0] for blob in wires]
    digests = [parse_unit_metadata(member.blob).manifest.payload_digest for member in members]
    assert digests[0] == digests[1]
    choices[module + ".weight"].pop("activation_contract")
    choices[other + ".weight"]["activation_contract"] = FP8_T2
    plan.write_text(json.dumps(choices))
    swapped = tmp_path / "swapped"
    monkeypatch.setattr(sys, "argv", [str(swapped) if v == str(out) else v for v in sys.argv])
    export.main()
    alternate = load_file(str(swapped / "model.safetensors"))
    for name, wire in zip((module, other), wires):
        assert alternate[name + ".wire_bytes"].numpy().tobytes() == wire
    _install_vllm_stubs(monkeypatch)
    assert callable(fp8_route.build_tessera_fp8_method(schemes[module], module, "resident").apply)
    require_cuda()
    method, layer = load_layer(schemes[module], wires[0], 1)
    assert method.apply(layer, torch.ones(1, 256, device="cuda", dtype=torch.bfloat16)).isfinite().all()
