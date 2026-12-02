"""Use IMG-N's router and the loaded row-major expert weights on a single GB10."""
import json
import os
import time

import torch
from tessera.multi_term_nvfp4 import nvfp4_multi_term_gemm, quantize_nvfp4_multi_term_cuda
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import CompressedTensorsW4A4Nvfp4MoEMethod


def install(terms):
    if terms not in (1, 2):
        raise ValueError("TESSERA_EXP_NVFP4_TERMS must be 1 or 2")

    def loaded(self, layer):
        if not torch.equal(layer.w13_weight_global_scale[:, 0], layer.w13_weight_global_scale[:, 1]):
            raise ValueError("w1 and w3 need a shared scale")
        for name in ("w13", "w2"):
            setattr(layer, name + "_weight", getattr(layer, name + "_weight_packed"))
            delattr(layer, name + "_weight_packed")
            scale = getattr(layer, name + "_weight_global_scale")
            if name == "w13":
                scale = scale[:, 0]
            setattr(layer, name + "_weight_scale_2", scale.reciprocal())
        self.trace = open(os.environ["TESSERA_EXP_TRACE"], "a", buffering=1)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if shared_experts is not None or layer.apply_router_weight_on_input or layer.use_ep:
            raise ValueError("this experiment requires single-device LFM experts")
        out = torch.zeros_like(x)
        calls = 0
        for expert in topk_ids.unique().tolist():
            rows, slots = torch.where(topk_ids == expert)
            for tokens, positions in zip(rows.split(8), slots.split(8), strict=True):
                def project(value, name):
                    weight = tuple(getattr(layer, name + suffix)[expert] for suffix in
                                   ("_weight", "_weight_scale", "_weight_scale_2"))
                    planes = quantize_nvfp4_multi_term_cuda(value.contiguous(), terms)
                    return nvfp4_multi_term_gemm(planes, (weight[0], weight[1].view(torch.uint8), weight[2]))
                gate, up = project(x[tokens], "w13").chunk(2, -1)
                y = project(torch.nn.functional.silu(gate) * up, "w2")
                out.index_add_(0, tokens, (y * topk_weights[tokens, positions, None]).to(x.dtype))
                calls += 2
        self.trace.write(json.dumps([time.monotonic(), len(x), terms, calls]) + "\n")
        return out

    cls = CompressedTensorsW4A4Nvfp4MoEMethod
    cls.process_weights_after_loading = loaded
    cls.is_monolithic = property(lambda self: False)
    cls.get_fused_moe_quant_config = lambda self, layer: None
    cls.apply = apply
