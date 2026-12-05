"""Check Qwen4 stacked names against the installed vLLM loader."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel


def check(selection, index):
    mapper = Qwen4ExpModel.hf_to_vllm_mapper
    targets = {
        name.removeprefix("model.language_model.")
        for group in selection["config_groups"].values()
        for name in group["targets"]
    }
    constituents = {
        "in_proj_qkvz": (("in_proj_qkv", (0, 1, 2)), ("in_proj_z", 3)),
        "in_proj_ba": (("in_proj_b", 0), ("in_proj_a", 1)),
    }
    expected = {}
    gdn = set()
    for owner in sorted(targets):
        parent, _, component = owner.rpartition(".")
        if component not in constituents:
            continue
        gdn.add(owner)
        for role, shard in constituents[component]:
            expected[f"{parent}.{role}.weight"] = (owner, owner + ".weight", shard)
        for suffix in ("wire_bytes", "trellis_input_global_scale"):
            key = f"{owner}.{suffix}"
            expected[key] = (owner, key, None)

    differences = []
    collisions = set()
    for key, (owner, mapped, shard) in expected.items():
        actual = mapper._map_name_with_shard(key)
        if actual != (mapped, shard):
            collisions.add(owner)
            differences.append([key, actual, (mapped, shard)])

    source_names = {key.removeprefix("model.language_model.") for key in index["weight_map"]}
    fused_names = {owner + ".wire_bytes" for owner in targets}
    other = sorted((source_names | fused_names) - expected.keys())
    mappings = [[key, mapper._map_name_with_shard(key)] for key in other]
    encoded = json.dumps(mappings, separators=(",", ":")).encode()
    return {
        "gdn_owners": len(gdn),
        "gdn_name_checks": len(expected),
        "colliding_owners": len(collisions),
        "differences": differences,
        "other_names": len(other),
        "other_names_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def check_attention():
    """Check the standard CUDA forward path with controlled CPU kernel writes."""
    tokens = torch.arange(1, 5, dtype=torch.bfloat16).view(-1, 1)
    actual = 2
    layer = SimpleNamespace(
        prefix="gdn", _ba_stream=None, enable_fused_gdn_spec_decode=False,
        gqa_interleaved_layout=False, _fused_gdn_gated_rms_norm=None,
        tp_size=1, num_v_heads=1, key_dim=1, value_dim=1, head_v_dim=1,
        head_k_dim=1, disable_tp_for_ba_proj=False, use_replayssm=False,
        enable_packed_recurrent_decode=True, kv_cache=(None, None),
        conv1d=SimpleNamespace(weight=torch.ones(3, 1, 1), bias=None),
        activation="silu", A_log=None, dt_bias=None,
        in_proj_qkvz=lambda x: (x.expand(-1, 4), None),
        in_proj_ba=lambda x: (x.expand(-1, 2), None),
        norm=lambda values, gate: values, out_proj=lambda x: (x, None),
        _warmup_prefill_kernels=Mock(),
    )
    attention = gdn.QwenGatedDeltaNetAttention
    for name in ("split_ba", "_output_projection", "_forward_core", "_forward_core_decode_non_spec"):
        setattr(layer, name, MethodType(getattr(attention, name), layer))

    metadata = object.__new__(gdn.GDNAttentionMetadata)
    metadata.spec_sequence_masks = None
    metadata.num_prefills = 0
    metadata.num_decodes = metadata.num_actual_tokens = actual
    metadata.non_spec_state_indices_tensor = torch.arange(actual)
    context = SimpleNamespace(attn_metadata=None)
    empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        return empty(*args, **kwargs).fill_(float("nan"))

    def core(qkv, b, a, output, *, layer_name):
        layer._forward_core(qkv, b, a, output)

    def recurrent_write(*, mixed_qkv, out, **kwargs):
        out[:, 0, 0, 0].copy_(mixed_qkv[:, -1] * 3)

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, "empty", poisoned_empty))
        stack.enter_context(patch.object(torch.ops.vllm, "qwen_gdn_attention_core", core))
        stack.enter_context(patch.object(gdn, "get_forward_context", return_value=context))
        stack.enter_context(patch.object(gdn, "is_conv_state_dim_first", return_value=True))
        stack.enter_context(patch.object(gdn, "causal_conv1d_update", side_effect=lambda qkv, *a, **kw: qkv))
        stack.enter_context(patch.object(gdn, "fused_recurrent_gated_delta_rule_packed_decode", recurrent_write))
        warmup = attention.forward_cuda(layer, tokens)
        context.attn_metadata = {layer.prefix: metadata}
        decode = attention.forward_cuda(layer, tokens)
    layer._warmup_prefill_kernels.assert_called_once()
    report = {
        "warmup_zero": torch.equal(warmup, torch.zeros_like(tokens)),
        "decode_active": torch.equal(decode[:actual], torch.tensor([[3], [6]], dtype=tokens.dtype)),
        "decode_padding_zero": torch.equal(decode[actual:], torch.zeros_like(tokens[actual:])),
    }
    if not all(report.values()):
        raise AssertionError(f"Qwen4 GDN allocation (#2503): {report}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "index", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    report = check(json.loads(args.selection.read_bytes()), json.loads(args.index.read_bytes()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if (report["gdn_owners"], report["gdn_name_checks"], report["colliding_owners"]) != (60, 240, 0):
        raise ValueError(
            "{colliding_owners} of {gdn_owners} GDN owners collide "
            "in {gdn_name_checks} name checks".format(**report)
        )
    if args.baseline:
        before = json.loads(args.baseline.read_bytes())
        for field in ("other_names", "other_names_sha256"):
            if before[field] != report[field]:
                raise ValueError(f"Non-GDN mappings differ from the pinned image: {field}")
    report["attention"] = check_attention()
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
