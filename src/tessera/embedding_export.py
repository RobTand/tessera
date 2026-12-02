"""Plan and write an explicitly selected input vocabulary."""
from __future__ import annotations

from safetensors import safe_open
import torch

from .alphabet import grid_for_name
from .embedding_layout import EmbeddingLayout
from .export import _plan_for, _recipe_kwargs, encode_linear, served_recipe
from .fused import pack_fused
from .grammar import require_column_groups
from .linear_encoding import DEFAULT_HALF
from .serving.contract import classify_construction, construction_entry
from .serving.scheme import STRUCTURE_EMBEDDING, _refuse_an_unreadable_rung
from .serving_parts import vocab_parallel_rows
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
    if not ties or any(value is not False for value in ties):
        raise ValueError("independent gather requires tie_word_embeddings explicitly false")
    sources = [shard for shard, names in shards.items() if EMBEDDING_WEIGHT in names]
    if len(sources) != 1 or any(OWNER + ".wire_bytes" in names for names in shards.values()):
        raise ValueError("expected one source weight and no existing wire_bytes")
    if sum("lm_head.weight" in names for names in shards.values()) != 1:
        raise ValueError("untied vocabulary requires one independent lm_head.weight")
    with safe_open(str(src / sources[0]), framework="pt") as handle:
        tensor = handle.get_slice(EMBEDDING_WEIGHT)
        shape = tensor.get_shape()
        if tensor.get_dtype() not in ("BF16", "F16", "F32"):
            raise ValueError(f"unsupported source dtype {tensor.get_dtype()}")
    if shape != [text.get("vocab_size"), text.get("hidden_size")] or min(shape) <= 0:
        raise ValueError(f"{shape} must match positive vocab_size and hidden_size")
    rows, columns = shape
    grid, q256 = grid_for_name(spec["grid"]), spec["q256"]
    recipe = served_recipe(grid, q256)
    if grid.name not in ("BF16", "E4M3", "E2M1x2") or rows % grid.arity:
        raise ValueError(f"unsupported grid {grid.name} or incomplete tuple in {rows} rows")
    if fit_tp < 1 or vocab_parallel_rows(rows, 1) % fit_tp:
        raise ValueError(f"--fit-tp-size {fit_tp} must divide the padded vocabulary")
    _refuse_an_unreadable_rung(family_for(grid), grid.name, q256, EMBEDDING_WEIGHT)
    _plan_for(grid, q256, columns, recipe.body)
    if grid.arity == 2:
        require_column_groups(columns, DEFAULT_HALF)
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
    local = vocab_parallel_rows(rows, fit_tp)
    record = dict(structure=STRUCTURE_EMBEDDING, family=scheme["family"], grid=grid.name,
                  q256=q256, roles=[unit], rows=rows, cols=columns, wire_bytes=exported.exact_bytes,
                  container_bytes=len(blob), resident_bytes_resident_mode=EmbeddingLayout(meta, 0, rows).resident_bytes(),
                  resident_bytes_by_rank=[
                      EmbeddingLayout(meta, min(rank * local, rows), min((rank + 1) * local, rows)).resident_bytes()
                      for rank in range(fit_tp)])
    twin = read_unit_artifact(exported.blob).to(torch.bfloat16) if stock_twin else None
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8), scheme, record, twin
