"""Checkpoint names and stock weight planes. Name discovery needs no tensor runtime."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import re


def _group(prefix, owner, members):
    leaves = "|".join(map(re.escape, members))
    return re.compile(rf"^({prefix})({leaves})\.weight$"), owner, members


FUSED = (
    _group(r".*\.self_attn\.", "qkv_proj", ("q_proj", "k_proj", "v_proj")),
    # The inverse loader chooses the first rule for each owner and prefix.
    _group(r".*\.ffn\.shared_experts\.", "gate_up_proj", ("w1", "w3")),
    _group(r"(?!.*\.experts\.\d+\.).*\.", "gate_up_proj", ("gate_proj", "up_proj")),
    _group(r".*\.feed_forward\.", "w13", ("w1", "w3")),
    _group(r".*\.attn\.", "fused_wqa_wkv", ("wq_a", "wkv")),
    _group(r".*\.compressor\.", "fused_wkv_wgate", ("wkv", "wgate")),
)
QWEN4_FUSED = (
    ("linear_attn", "in_proj_qkvz", ("in_proj_qkv", "in_proj_z")),
    ("linear_attn", "in_proj_ba", ("in_proj_b", "in_proj_a")),
    ("ple", "kv_proj", ("key_proj", "value_proj")),
)
GLM_FUSED = (
    _group(r".*\.self_attn\.", "in_proj_qkvbfg_a",
           ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")),
    _group(r".*\.self_attn\.", "fused_qkv_a_proj", ("q_a_proj", "kv_a_proj_with_mqa")),
    _group(r".*\.self_attn\.indexer\.", "wk_weights_proj", ("wk", "weights_proj")),
)


def glm_attention_kind(tensor_name, config):
    text = (config or {}).get("text_config", config or {})
    match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.", tensor_name)
    kinds = text.get("layer_types", ())
    if match and int(match[1]) < len(kinds):
        return kinds[int(match[1])]
    return None


def _linear_attention(name, prefix, config, names):
    kind = glm_attention_kind(name, config)
    return kind == "linear_attention" if kind is not None else names is not None and prefix + "b_proj.weight" in names


def _query_rank(name, prefix, config, names):
    return (config or {}).get("text_config", config or {}).get("q_lora_rank", 0) is not None


def _gated_compression(name, prefix, config, names):
    ratios = (config or {}).get("text_config", config or {}).get("compress_ratios", ())
    layer = BODY_LAYER.match(name)
    if layer and int(layer[1]) < len(ratios):
        return ratios[int(layer[1])] > 1
    return names is None or prefix + "wgate.weight" in names


@dataclass(frozen=True)
class DraftRewrite:
    architecture: str
    prefix: str
    insert: str = ""
    relative: bool = False
    shared_vocabulary: bool = False

    def rewrite(self, module, first_layer, count):
        if type(first_layer) is not int or type(count) is not int or first_layer < 0 or count <= 0:
            return None
        match = re.fullmatch(re.escape(self.prefix) + r"(\d+)\.(.+)", module)
        if not match or not first_layer <= int(match[1]) < first_layer + count:
            return None
        if self.insert and match[2].startswith(self.insert):
            return None
        index = int(match[1]) - (first_layer if self.relative else 0)
        return f"{self.prefix}{index}.{self.insert}{match[2]}"


_DRAFTS = (
    DraftRewrite("Glm5NextMTPModel", "model.layers.", insert="mtp_block."),
    DraftRewrite("Qwen4ExpMTP", "mtp.layers.", relative=True, shared_vocabulary=True),
)


def _stacked_groups(mapping):
    """Accept packed_modules_mapping or vLLM's (owner, source, shard) rows."""
    if not isinstance(mapping, dict):
        groups = {}
        for owner, source, shard in mapping:
            groups.setdefault(owner, []).append((shard, source))
        mapping = {}
        for key, rows in groups.items():
            if all(type(shard) is int for shard, _ in rows):
                rows.sort()
                if [shard for shard, _ in rows] != list(range(len(rows))):
                    raise ValueError(f"invalid stacked_params_mapping shard indices for {key}")
            mapping[key] = [source for _, source in rows]
    for owner, sources in mapping.items():
        members = tuple(source.strip(".") for source in sources)
        if not members or len(set(members)) != len(members):
            raise ValueError(f"invalid stacked_params_mapping members for {owner}")
        yield _group(r"(?!.*\.experts\.\d+\.).*\.", owner.strip("."), members)


@dataclass(frozen=True)
class CheckpointLayoutDescriptor:
    body_layer_pattern: str = r"^(?:model\.(?:[^.]+\.)*)?layers\.(\d+)\."
    moe_owners: tuple = ("mlp", "feed_forward", "ffn")
    fused_groups: tuple = FUSED
    embedding_weights: tuple = ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                                "language_model.model.embed_tokens.weight", "embed.weight")
    lm_head_weights: tuple = ("lm_head.weight", "head.weight")
    vision_linear_patterns: tuple = (
        r"model\.visual\.(?:blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
        r"|merger\.(?:proj|gate_proj|up_proj|down_proj))\.weight",
        r"(?:vision\.blocks\.\d+|aligner)\..+\.weight",
    )
    mtp_layer_patterns: tuple = (r"^mtp\.(?:layers\.)?(\d+)\.",)
    mtp_draft_descriptors: tuple = _DRAFTS
    draft: DraftRewrite | None = None
    separate_qkv: bool = False
    merged_aliases: tuple = ((re.compile(r"^(.*\.)qkv\.weight$"), "qkv_proj"),)
    conditions: tuple = (("fused_wkv_wgate", _gated_compression),)

    @classmethod
    def from_config(cls, config, *, architecture=None, stacked_params_mapping=None):
        config = config or {}
        architecture = architecture or (config.get("architectures") or [None])[0]
        layout = LAYOUTS.get(architecture, DEFAULT_LAYOUT)
        if stacked_params_mapping is None:
            stacked_params_mapping = config.get("stacked_params_mapping")
        if stacked_params_mapping:
            return replace(layout, fused_groups=(*_stacked_groups(stacked_params_mapping), *layout.fused_groups))
        return layout

    def fused_module(self, name, *, config=None, tensor_names=None):
        for pattern, owner, members in self.fused_groups:
            match = pattern.match(name)
            if match:
                prefix = match[1]
                for target, applies in self.conditions:
                    if target == owner and not applies(name, prefix, config, tensor_names):
                        return None
                return prefix + owner, tuple(prefix + leaf + ".weight" for leaf in members)
        return None


DEFAULT_LAYOUT = CheckpointLayoutDescriptor()
LAYOUTS = {
    "Glm5NextForConditionalGeneration": replace(
        DEFAULT_LAYOUT, draft=_DRAFTS[0], separate_qkv=True, merged_aliases=(),
        fused_groups=GLM_FUSED + tuple(rule for rule in FUSED if rule[1] != "qkv_proj"),
        conditions=(*DEFAULT_LAYOUT.conditions, ("in_proj_qkvbfg_a", _linear_attention),
                    ("fused_qkv_a_proj", _query_rank))),
    "Qwen4MoeForConditionalGeneration": replace(
        DEFAULT_LAYOUT, draft=_DRAFTS[1],
        fused_groups=tuple(_group(rf"model\.language_model\.layers\.\d+\.{block}\.", owner, members)
                           for block, owner, members in QWEN4_FUSED) + FUSED),
}
BODY_LAYER = re.compile(DEFAULT_LAYOUT.body_layer_pattern)
MOE_OWNER = "(?:" + "|".join(map(re.escape, DEFAULT_LAYOUT.moe_owners)) + ")"
MOE_ROUTER = re.compile(rf"^(?P<moe>.*\.{MOE_OWNER})\.(?:gate|router)\.weight$")
MTP_LAYER = re.compile("|".join(DEFAULT_LAYOUT.mtp_layer_patterns))
MTP_DRAFT_ARCHITECTURES = {name: layout.draft.architecture for name, layout in LAYOUTS.items()
                           if layout.draft and layout.draft.relative}
VISION_LINEAR = re.compile(r"^(?:" + "|".join(DEFAULT_LAYOUT.vision_linear_patterns) + ")$")
MERGED_ALIASES = DEFAULT_LAYOUT.merged_aliases
SEPARATE_QKV_ARCHITECTURES = frozenset(name for name, layout in LAYOUTS.items() if layout.separate_qkv)


def is_lm_head_weight(key):
    return key in DEFAULT_LAYOUT.lm_head_weights or key.endswith(".lm_head.weight")


def fused_module(tensor_name, architecture=None, *, config=None, tensor_names=None, stacked_params_mapping=None):
    layout = CheckpointLayoutDescriptor.from_config(config, architecture=architecture,
                                                     stacked_params_mapping=stacked_params_mapping)
    return layout.fused_module(tensor_name, config=config, tensor_names=tensor_names)


def rewrite_draft(module, architectures, first_layer, count, *, relative):
    for draft in DEFAULT_LAYOUT.mtp_draft_descriptors:
        if draft.relative == relative and architectures == [draft.architecture]:
            return draft.rewrite(module, first_layer, count)
    return None


def classify_scale_companion(tensor_name, all_tensor_names) -> str | None:
    """Return the single companion of a checkpoint weight, including bare parameters."""
    candidates = [tensor_name + "_scale_inv"]
    if tensor_name.endswith(".weight"):
        candidates.append(tensor_name.removesuffix(".weight") + ".scale")
    found = [key for key in candidates if key in all_tensor_names]
    if len(found) > 1:
        raise ValueError(f"{tensor_name}: ambiguous scale companions {found}")
    return found[0] if found else None


def logical_weight_shape(shape, weight_dtype, scale_shape=None):
    if weight_dtype not in ("I8", "U8"):
        return tuple(shape)
    if len(shape) != 2 or shape[1] % 16 or tuple(scale_shape or ()) != (shape[0], shape[1] // 16):
        raise ValueError(f"MXFP4 scale shape {scale_shape} does not cover packed shape {shape} in groups of 32")
    return shape[0], 2 * shape[1]


def _check_blocks(shape, block, scale_shape):
    if (len(shape) != 2 or not isinstance(block, (list, tuple)) or len(block) != 2
            or any(type(v) is not int or v <= 0 for v in block)):
        raise ValueError(f"invalid weight_block_size {block} for weight shape {shape}")
    expected = tuple(-(-n // b) for n, b in zip(shape, block))
    if tuple(scale_shape) != expected:
        raise ValueError(f"scale shape {scale_shape} must be {expected} for {shape} and weight_block_size {block}")


@dataclass(frozen=True)
class SourceWeightDescriptor:
    weight_dtype: str
    logical_shape: tuple
    scale_dtype: str | None = None
    block_shape: tuple | None = None
    packing_axis: int | None = None
    nibble_order: str | None = None

    @classmethod
    def from_headers(cls, quantization_config, weight_dtype, shape, scale_dtype=None, scale_shape=None):
        if weight_dtype in ("BF16", "F16", "F32") and scale_dtype is None:
            return cls(weight_dtype, tuple(shape))
        if scale_shape is None:
            raise ValueError(f"{weight_dtype} weight requires a companion scale")
        logical = logical_weight_shape(shape, weight_dtype, scale_shape)
        if weight_dtype in ("I8", "U8") and scale_dtype == "F8_E8M0":
            return cls(weight_dtype, logical, scale_dtype, (1, 32), 1, "low-first")
        if weight_dtype != "F8_E4M3" or scale_dtype not in ("F32", "F8_E8M0"):
            raise ValueError(f"unsupported weight_dtype={weight_dtype}, scale_dtype={scale_dtype}")
        block = (quantization_config or {}).get("weight_block_size")
        # A mixed checkpoint can store row-wise MXFP8 beside block FP8.
        if (scale_dtype == "F8_E8M0" and len(shape) == 2 and len(scale_shape) == 2
                and scale_shape[0] == shape[0] and (block is None or
                (shape[0] > 1 and block in ([32, 32], (32, 32))))):
            block = (1, 32)
        _check_blocks(shape, block, scale_shape)
        return cls(weight_dtype, logical, scale_dtype, tuple(block))


def unpack_mxfp4_nibbles(packed):
    """Keep both zero codes. The low nibble holds the even K position."""
    import torch

    if packed.ndim != 2 or packed.dtype not in (torch.uint8, torch.int8):
        raise ValueError("MXFP4 weight requires a 2-D I8 or U8 tensor")
    raw = packed.view(torch.uint8)
    return torch.stack((raw & 15, raw >> 4), dim=-1).flatten(1)


def _e8m0_f32(scale):
    import torch

    if scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
        raise ValueError("E8M0 scale requires F8_E8M0 or raw U8 bytes")
    words = scale.view(torch.uint8)
    if (words == 255).any():
        raise ValueError("E8M0 scale contains NaN (0xFF)")
    return torch.exp2(words.float() - 127)


def dequantize_mxfp4(packed, scale_e8m0, *, dtype=None):
    import torch
    from .e2m1_values import E2M1_VALUES

    shape = logical_weight_shape(packed.shape, "I8", scale_e8m0.shape)
    codes = unpack_mxfp4_nibbles(packed)
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    values = table.index_select(0, codes.flatten().int()).view(*scale_e8m0.shape, 32)
    return values.mul_(_e8m0_f32(scale_e8m0).unsqueeze(-1)).view(shape).to(dtype or torch.float32)


def dequantize_block_fp8(weight, scale, block_shape, *, dtype=None):
    import torch

    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError("block FP8 weight requires F8_E4M3")
    _check_blocks(weight.shape, block_shape, scale.shape)
    scales = scale if scale.dtype == torch.float32 else _e8m0_f32(scale)
    for axis, block in enumerate(block_shape):
        if block != 1:
            scales = scales.repeat_interleave(block, axis).narrow(axis, 0, weight.shape[axis])
    return weight.float().mul_(scales).to(dtype or torch.float32)


def read_source_weight(weight, scale=None, descriptor=None, *, dtype=None):
    """Decode only selected weights. A plain floating point tensor keeps its dtype."""
    import torch

    if scale is None and weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return weight
    if scale is None or descriptor is None:
        raise ValueError("stock weight requires a scale and a source descriptor")
    if descriptor.packing_axis is not None:
        return dequantize_mxfp4(weight, scale, dtype=dtype)
    return dequantize_block_fp8(weight, scale, descriptor.block_shape, dtype=dtype)


def source_plane_digest(weight, scale, descriptor):
    """Bind the physical planes even when two decodes have the same values."""
    import torch

    digest = hashlib.sha256(json.dumps(asdict(descriptor), sort_keys=True).encode())
    for plane in (weight, scale):
        digest.update(memoryview(plane.detach().contiguous().view(torch.uint8).cpu().numpy()))
    return digest.hexdigest()
