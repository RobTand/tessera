"""Plan and write an explicitly selected input vocabulary."""
from __future__ import annotations

from safetensors import safe_open
import torch

from .alphabet import grid_for_name
from .embedding_layout import EmbeddingLayout
from .vocab_geometry import embedding_partition, require_untied_embedding
from .export import _plan_for, _recipe_kwargs, encode_linear, served_recipe
from .fused import pack_fused
from .serving.contract import classify_construction, construction_entry
from .serving.scheme import STRUCTURE_EMBEDDING, _refuse_an_unreadable_rung, require_embedding_shape
from .serving_plan import family_for
from .unit_artifact import parse_unit_metadata, read_unit_artifact

EMBEDDING_WEIGHT = "model.embed_tokens.weight"
OWNER = EMBEDDING_WEIGHT.removesuffix(".weight")


def plan_embedding(src, shards, config, spec, fit_tp):
    entry = construction_entry(config.get("architectures", []))
    offered, pattern = classify_construction(entry, OWNER) if entry else (None, None)
    if offered != "offered" or not any(row["class"] == "VocabParallelEmbedding"
                                       and row["prefix_pattern"] == pattern
                                       for row in entry.get("offered_non_linear", ())):
        raise ValueError("no offered VocabParallelEmbedding in the construction receipt")
    text = config.get("text_config", config)
    ties = [scope["tie_word_embeddings"] for scope in (config, text) if "tie_word_embeddings" in scope]
    require_untied_embedding(ties, OWNER)
    sources = [shard for shard, names in shards.items() if EMBEDDING_WEIGHT in names]
    if len(sources) != 1 or any(OWNER + ".wire_bytes" in names for names in shards.values()):
        raise ValueError("expected one source weight and no existing wire_bytes")
    heads = [shard for shard, names in shards.items() if "lm_head.weight" in names]
    if len(heads) != 1:
        raise ValueError("untied vocabulary requires one independent lm_head.weight")
    with safe_open(str(src / sources[0]), framework="pt") as handle:
        tensor = handle.get_slice(EMBEDDING_WEIGHT)
        shape = tensor.get_shape()
        if tensor.get_dtype() not in ("BF16", "F16", "F32"):
            raise ValueError(f"unsupported source dtype {tensor.get_dtype()}")
    if shape != [text.get("vocab_size"), text.get("hidden_size")] or min(shape) <= 0:
        raise ValueError(f"{shape} must match positive vocab_size and hidden_size")
    with safe_open(str(src / heads[0]), framework="pt") as handle:
        head_shape = handle.get_slice("lm_head.weight").get_shape()
        if head_shape != shape:
            raise ValueError(f"lm_head.weight shape {head_shape} must match vocabulary shape {shape}")
    rows, columns = shape
    grid, q256 = grid_for_name(spec["grid"]), spec["q256"]
    recipe = served_recipe(grid, q256)
    require_embedding_shape(grid.name, rows, columns, EMBEDDING_WEIGHT)
    embedding_partition(rows, fit_tp, 0)
    _refuse_an_unreadable_rung(family_for(grid), grid.name, q256, EMBEDDING_WEIGHT)
    _plan_for(grid, q256, columns, recipe.body)
    return grid, q256, recipe


def encode_embedding(weight, plan, *, verify, fit_tp, stock_twin):
    grid, q256, recipe = plan
    exported = encode_linear(weight.float(), grid=grid, q256=q256, name=EMBEDDING_WEIGHT,
                             verify=verify, **_recipe_kwargs(recipe))
    rows, columns = weight.shape
    role = "embed_tokens"
    blob = pack_fused([(role, rows, exported.blob)])
    meta = parse_unit_metadata(exported.blob)
    scheme = dict(structure=STRUCTURE_EMBEDDING, family=family_for(grid), grid=grid.name,
                  q256=q256, body=recipe.body.name, plane=recipe.scale_plane.name,
                  rows=rows, columns=columns, roles=[[role, rows]], wire_bytes=len(blob))
    unit = dict(tensor=EMBEDDING_WEIGHT, role=role, family=scheme["family"], grid=grid.name,
                q256=q256, rows=rows, cols=columns, wire_bytes=exported.exact_bytes,
                blob_bytes=len(exported.blob), wire_bpp=float(exported.bpp))
    partitions = (embedding_partition(rows, fit_tp, rank) for rank in range(fit_tp))
    record = dict(structure=STRUCTURE_EMBEDDING, family=scheme["family"], grid=grid.name,
                  q256=q256, roles=[unit], rows=rows, cols=columns, wire_bytes=exported.exact_bytes,
                  container_bytes=len(blob), resident_bytes_resident_mode=EmbeddingLayout(meta, 0, rows).resident_bytes(),
                  resident_bytes_by_rank=[
                      EmbeddingLayout(meta, start, stop).resident_bytes() for _, start, stop in partitions])
    twin = read_unit_artifact(exported.blob).to(torch.bfloat16) if stock_twin else None
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8), scheme, record, twin
