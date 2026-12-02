"""Use IMG-N's router and row-major expert weights via GPU-routed multi-term NVFP4 on GB10."""
import atexit
import json
import os
import socket
import threading

import torch
from tessera.multi_term_nvfp4 import _activation, nvfp4_multi_term_routed_moe
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (
    CompressedTensorsW4A4Nvfp4MoEMethod,
)

_LOCK = threading.Lock()
_COUNTERS = {}
_META = {}
_SERVER_STARTED = False


def _snapshot_payload(device):
    if device is not None and torch.cuda.is_available():
        torch.cuda.set_device(device)
    with _LOCK:
        layers = {name: counter.cpu().tolist() for name, counter in sorted(_COUNTERS.items())}
        meta = dict(_META)
    meta["layers"] = layers
    return json.dumps(meta).encode("utf-8")


def _start_counter_server(sock_path, device):
    global _SERVER_STARTED
    with _LOCK:
        if _SERVER_STARTED:
            return
        _SERVER_STARTED = True
    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            try:
                conn.sendall(_snapshot_payload(device))
            except OSError:
                pass
            finally:
                conn.close()

    threading.Thread(target=serve, name="tessera-counter-srv", daemon=True).start()


def install(terms):
    if terms not in (1, 2):
        raise ValueError("TESSERA_EXP_NVFP4_TERMS must be 1 or 2")

    final_path = os.environ.get("TESSERA_EXP_COUNTER_FINAL")
    sock_path = os.environ.get("TESSERA_EXP_COUNTER_SOCK")
    device_holder = [None]

    if final_path:
        def _dump_final():
            if not _COUNTERS:
                return
            try:
                with open(final_path, "wb") as handle:
                    handle.write(_snapshot_payload(device_holder[0]))
            except OSError:
                pass
        atexit.register(_dump_final)

    def loaded(self, layer):
        act = getattr(layer, "activation", None)
        act_name = act.value if hasattr(act, "value") else act
        _activation(act_name)
        for attr in ("swiglu_alpha", "swiglu_beta", "swiglu_limit"):
            if getattr(layer, attr, None) is not None:
                raise ValueError(f"unsupported non-default {attr}={getattr(layer, attr)!r}")
        if not torch.equal(layer.w13_weight_global_scale[:, 0], layer.w13_weight_global_scale[:, 1]):
            raise ValueError("w1 and w3 need a shared scale")
        for name in ("w13", "w2"):
            setattr(layer, name + "_weight", getattr(layer, name + "_weight_packed").contiguous())
            delattr(layer, name + "_weight_packed")
            scale = getattr(layer, name + "_weight_global_scale")
            if name == "w13":
                scale = scale[:, 0]
            setattr(layer, name + "_weight_scale_2", scale.reciprocal().contiguous())
        layer._tessera_w13 = (
            layer.w13_weight,
            layer.w13_weight_scale.view(torch.uint8).contiguous(),
            layer.w13_weight_scale_2,
        )
        layer._tessera_w2 = (
            layer.w2_weight,
            layer.w2_weight_scale.view(torch.uint8).contiguous(),
            layer.w2_weight_scale_2,
        )
        dev = layer.w13_weight.device
        device_holder[0] = dev
        counter = torch.zeros(4, dtype=torch.int64, device=dev)
        layer._tessera_counter = counter
        with _LOCK:
            layer_name = getattr(layer, "layer_name", f"layer-{len(_COUNTERS)}")
            _COUNTERS[layer_name] = counter
            _META["terms"] = terms
            _META["activation"] = act_name
        if sock_path:
            _start_counter_server(sock_path, dev)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if shared_experts is not None or layer.apply_router_weight_on_input or layer.use_ep:
            raise ValueError("this experiment requires single-device LFM experts")
        ctx = get_forward_context()
        ip = getattr(ctx, "is_padding", None)
        is_padding = ip if isinstance(ip, torch.Tensor) else None
        return nvfp4_multi_term_routed_moe(
            x.contiguous(),
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            layer._tessera_w13,
            layer._tessera_w2,
            terms,
            is_padding=is_padding,
            activation="silu",
            call_counter=layer._tessera_counter,
        )

    cls = CompressedTensorsW4A4Nvfp4MoEMethod
    cls.process_weights_after_loading = loaded
    cls.is_monolithic = property(lambda self: False)
    cls.get_fused_moe_quant_config = lambda self, layer: None
    cls.apply = apply

    # Upstream vLLM ShortConv.forward_cuda (short_conv.py:253-258) computes
    # contextualized_states when attn_metadata is None (is_profile=True during
    # profile_run and flashinfer_autotune) and returns it without writing the
    # in-place `output` buffer, leaving torch.empty_like(hidden_states)
    # uninitialized while is_padding is False. Copy that finite result into
    # `output` on the profile-only path while keeping active tokens fail-closed.
    if not getattr(ShortConv.forward_cuda, "_tessera_profile_copy_patched", False):
        orig_short_conv = ShortConv.forward_cuda

        def _short_conv_forward_cuda(self, hidden_states, output):
            res = orig_short_conv(self, hidden_states, output)
            if res is not None:
                output.copy_(res)
            return res

        _short_conv_forward_cuda._tessera_profile_copy_patched = True
        ShortConv.forward_cuda = _short_conv_forward_cuda
