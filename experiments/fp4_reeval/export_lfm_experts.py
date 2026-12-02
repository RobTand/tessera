"""Write a stock compressed-tensors LFM checkpoint with NVFP4 routed experts."""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from vllm import _custom_ops

from tessera.multi_term_nvfp4 import _PEAK
from tessera.stock import NVFP4_INPUTS, NVFP4_PACK_QUANTIZED, NVFP4_WEIGHTS, stock_quantization_config


def export(source, dest):
    dest.mkdir()
    config = json.loads((source / "config.json").read_text())
    group = dict(targets=["re:.*[.]experts[.].*"], weights=NVFP4_WEIGHTS,
                 input_activations=NVFP4_INPUTS, format=NVFP4_PACK_QUANTIZED)
    config["quantization_config"], _ = stock_quantization_config({"experts": group}, ["re:.*[.]short_conv[.].*"])
    index = {}
    with safe_open(source / "model.safetensors", framework="pt") as tensors:
        dense = {k: tensors.get_tensor(k) for k in tensors.keys() if ".experts." not in k}
        def write(name, state):
            save_file(state, str(dest / name))
            index.update(dict.fromkeys(state, name))
        write("dense.safetensors", dense)
        for layer in range(config["num_dense_layers"], config["num_hidden_layers"]):
            state = {}
            for expert in range(config["num_experts"]):
                prefix = f"model.layers.{layer}.feed_forward.experts.{expert}."
                for projections in (("w1", "w3"), ("w2",)):
                    weights = [tensors.get_tensor(prefix + p + ".weight").cuda() for p in projections]
                    divisor = (_PEAK / torch.stack([w.abs().amax().float() for w in weights]).max()).reshape(1)
                    for proj, weight in zip(projections, weights, strict=True):
                        q, sf = _custom_ops.scaled_fp4_quant(weight, divisor, is_sf_swizzled_layout=False)
                        base = prefix + proj + "."
                        state[base + "weight_packed"] = q.cpu()
                        state[base + "weight_scale"] = sf.view(torch.float8_e4m3fn).cpu()
                        state[base + "weight_global_scale"] = divisor.cpu()
                        state[base + "input_global_scale"] = torch.tensor([896.])
            write(f"layer-{layer}.safetensors", state)
    (dest / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    for path in source.iterdir():
        if path.name.startswith(("tokenizer", "generation_config", "chat_template")):
            shutil.copyfile(path, dest / path.name)
    (dest / "config.json").write_text(json.dumps(config))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
