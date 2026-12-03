"""Use IMG-N's router and row-major expert weights via GPU-routed multi-term NVFP4 on GB10."""
import atexit
from functools import wraps
from types import MethodType
import json
import os
import socket
import threading

import torch
from tessera.multi_term_nvfp4 import nvfp4_multi_term_routed_moe
from tessera.serving import stock_nvfp4_t2
from tessera.serving.padding_mask import local_t2_rows, runtime_padding_mask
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

    cls = CompressedTensorsW4A4Nvfp4MoEMethod
    if not stock_nvfp4_t2.install():
        raise RuntimeError("NVFP4 experiment requires the inspected stock adapter")
    original = cls.process_weights_after_loading

    def apply_t1(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if shared_experts is not None:
            raise ValueError("T1 control requires separate routed experts")
        pad = runtime_padding_mask(x.shape[0], x.device, local_rows=local_t2_rows(self.moe))
        return nvfp4_multi_term_routed_moe(
            x, topk_ids, topk_weights, self.stock_t2.w13, self.stock_t2.w2, 1,
            is_padding=pad, call_counter=self.stock_t2.calls)

    @wraps(original)
    def loaded(self, layer):
        original(self, layer)
        binding = getattr(self, "stock_t2", None)
        if binding is None:
            raise ValueError(f"{layer.layer_name} is outside the inspected NVFP4 experiment scope")
        dev = binding.w13[0].device
        binding.calls = torch.zeros(4, dtype=torch.int64, device=dev)
        if terms == 1:
            self.apply = MethodType(apply_t1, self)
        device_holder[0] = dev
        with _LOCK:
            _COUNTERS[layer.layer_name] = binding.calls
            _META.update(terms=terms, activation="silu")
        if sock_path:
            _start_counter_server(sock_path, dev)

    cls.process_weights_after_loading = loaded
