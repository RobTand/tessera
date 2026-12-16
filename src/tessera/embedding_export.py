"""Plan and write an explicitly selected input vocabulary."""
from __future__ import annotations

from dataclasses import dataclass

from safetensors import safe_open
import torch

from .alphabet import PayloadGrid, grid_for_name
from .wire_recipes import WireRecipe
from .e2m1_scales import static_global_ratio
from .arithmetic_models import validate_platform_token
from .e4m3_operands import CUDA_PLUGIN_MIN_CAPABILITY, library_for
from .embedding_layout import EmbeddingLayout
from .metadata import TESSERA_MCW1, module_activation_contract, requires_input_global_scale
from .mcw1_plan import mcw1_bands
from .mcw1_wire import MCW1_BLOCK_ELEMS, mcw1_carry_payload_bytes, mcw1_slice_resident_bytes, parse_mcw1
from .resident_pricing import (FUSED_RATE_MAX, is_rdna_pricing_backend, is_unified_memory_platform,
                               mcw1_rank_resident_bytes, pricing_backend, rdna_group_rates)
from .shared_alphabet import stored_unit
from .structure import STRUCTURE_TIED_VOCAB, declared_tp_axis
from .vocab_geometry import (VOCAB_OWNER as OWNER, embedding_owner, embedding_partition,
                             is_embedding_weight as is_embedding_weight, require_tied_vocab,
                             require_untied_embedding, require_vocab_keys, tied_partition)
from .export import _plan_for, _recipe_kwargs, encode_linear, served_recipe
from .fused import pack_fused
from .serving.contract import classify_construction, construction_entry, is_lm_head_weight
from .serving.dispatch_spec import e2m1_shape_reason, fused_dense_shape_reason
from .serving.scheme import (STRUCTURE_EMBEDDING, _refuse_an_unreadable_rung, checked_activation_map,
                             dense_scale_groups, require_embedding_shape, validate_tessera_scheme)
from .serving_parts import dense_resident_bytes_resident_mode, host_pinned_record
from .serving_plan import family_for, is_mcw1_entry, is_passthrough_entry, normalize_mcw1_entry
from .unit_artifact import parse_unit_metadata, read_unit_artifact

EMBEDDING_WEIGHT = "model.embed_tokens.weight"
#: Architectures admitted by ``embedding_export`` without a
#: ``VocabParallelEmbedding`` row in ``runtime_contract.json``'s
#: ``offered_non_linear`` census, because the architecture's model constructor
#: omits ``quant_config`` and is wired selectively via
#: ``serving.projection_routes._install_embedding``. Each entry must match a
#: committed construction measurement (for Qwen4:
#: ``docs/measurements/construction/qwen4-35b-a3b-qwen4-5774.json``).
SELECTIVE_EMBEDDING_OWNERS = {
    "Qwen4MoeForConditionalGeneration": "language_model.model.embed_tokens",
}
#: The fused window library family of each CUDA tied vocabulary; its priced library is in the scheme.
TIED_LIBRARY_FAMILY = {"TESSERA_BF16": "value", "TESSERA_FP8": "e4m3", "TESSERA_NVFP4": "e2m1"}


@dataclass(frozen=True)
class EmbeddingPlan:
    grid: PayloadGrid
    q256: int
    recipe: WireRecipe
    structure: str
    operator: str
    backend: str
    native_library: str | None = None
    weight_name: str = EMBEDDING_WEIGHT
    owner: str = OWNER
    platform: str | None = None
    activation_operators: dict[str, str] | None = None


@dataclass(frozen=True)
class Mcw1EmbeddingPlan:
    """An untied input vocabulary served as one MCW1 row-gather unit (``tessera.mcw1_plan``)."""

    recipe: dict
    rows: int
    columns: int
    weight_name: str = EMBEDDING_WEIGHT
    owner: str = OWNER
    structure: str = STRUCTURE_EMBEDDING
    body = "MCW1"


def _require_tied_serving(family, rows, columns, rates, backend):
    """Refuse a tied vocabulary that the selected platform's fused gather and projection cannot serve."""
    if is_rdna_pricing_backend(backend):
        rdna_group_rates(rates)
        return
    reason = (e2m1_shape_reason if family == "TESSERA_NVFP4" else fused_dense_shape_reason)(rows, columns)
    if reason is None and (max(rates) > FUSED_RATE_MAX or max(rates) - min(rates) > 1):
        reason = (f"column rates {sorted(set(rates))}; the fused lane reads one rate or two adjacent rates "
                  f"in 1..{FUSED_RATE_MAX}")
    if reason is not None:
        raise ValueError(f"{OWNER}: CUDA tied_vocab cannot serve {rows} rows per rank: {reason}")


def plan_embedding(src, shards, config, spec, fit_tp, *, platform=None, weight_name=EMBEDDING_WEIGHT):
    if is_passthrough_entry(spec):
        raise ValueError(f"{weight_name}: a passthrough entry {spec!r} has no vocabulary wire to plan")
    if platform is not None:
        validate_platform_token(platform, "target_platform")
    owner = embedding_owner(weight_name)
    declared_tp_axis(spec, owner, vocab=True)
    text = config.get("text_config", config)
    ties = [scope["tie_word_embeddings"] for scope in (config, text) if "tie_word_embeddings" in scope]
    tied = any(v is True for v in ties)
    if tied and is_mcw1_entry(spec):
        raise ValueError(f"{weight_name}: an MCW1 body gathers input rows and cannot project a tied output head; "
                         "it needs tie_word_embeddings explicitly false")
    if tied:
        if weight_name != EMBEDDING_WEIGHT:
            raise ValueError(f"{weight_name}: tied_vocab requires {EMBEDDING_WEIGHT}")
        require_tied_vocab(config.get("architectures"), ties)
        require_vocab_keys((key for names in shards.values() for key in names), [EMBEDDING_WEIGHT])
    else:
        entry = construction_entry(config.get("architectures", []))
        offered, pattern = classify_construction(entry, owner) if entry else (None, None)
        native = (offered == "offered"
                  and any(row["class"] == "VocabParallelEmbedding" and row["prefix_pattern"] == pattern
                          for row in entry.get("offered_non_linear", ())))
        selective = (entry is not None
                     and SELECTIVE_EMBEDDING_OWNERS.get(entry.get("architecture")) == pattern)
        if not (native or selective):
            raise ValueError("no offered VocabParallelEmbedding in the construction receipt")
        require_untied_embedding(ties, owner)
    sources = [shard for shard, names in shards.items() if weight_name in names]
    if len(sources) != 1 or any(owner + ".wire_bytes" in names for names in shards.values()):
        raise ValueError("expected one source weight and no existing wire_bytes")
    heads = [shard for shard, names in shards.items() if "lm_head.weight" in names]
    if not tied and len(heads) != 1:
        raise ValueError("untied vocabulary requires one independent lm_head.weight")
    with safe_open(str(src / sources[0]), framework="pt") as handle:
        tensor = handle.get_slice(weight_name)
        shape = tensor.get_shape()
        if tensor.get_dtype() not in (("BF16",) if tied else ("BF16", "F16", "F32")):
            raise ValueError(f"unsupported source dtype {tensor.get_dtype()}")
    if shape != [text.get("vocab_size"), text.get("hidden_size")] or min(shape) <= 0:
        raise ValueError(f"{shape} must match positive vocab_size and hidden_size")
    if not tied:
        with safe_open(str(src / heads[0]), framework="pt") as handle:
            head_shape = handle.get_slice("lm_head.weight").get_shape()
            if head_shape != shape:
                raise ValueError(f"lm_head.weight shape {head_shape} must match vocabulary shape {shape}")
    rows, columns = shape
    if is_mcw1_entry(spec):
        recipe = normalize_mcw1_entry(spec, weight_name)
        if columns % MCW1_BLOCK_ELEMS or recipe["split_row"] >= rows:
            raise ValueError(f"{weight_name}: MCW1 needs whole {MCW1_BLOCK_ELEMS}-column blocks and split_row "
                             f"below {rows} rows, got {columns} columns and split_row {recipe['split_row']}")
        embedding_partition(rows, fit_tp, 0)
        return Mcw1EmbeddingPlan(recipe, rows, columns, weight_name=weight_name, owner=owner)
    grid, q256 = grid_for_name(spec["grid"]), spec["q256"]
    recipe = served_recipe(grid, q256)
    require_embedding_shape(grid.name, rows, columns, weight_name)
    embedding_partition(rows, fit_tp, 0)
    family = family_for(grid)
    _refuse_an_unreadable_rung(family, grid.name, q256, weight_name)
    structure = STRUCTURE_TIED_VOCAB if tied else STRUCTURE_EMBEDDING
    fields = dict(spec, structure=structure)
    bindings = checked_activation_map(family, fields, owner)
    operator = module_activation_contract(family, fields, owner, platform=platform)
    backend = pricing_backend(platform)
    rates, _ = _plan_for(grid, q256, columns, recipe.body)
    library = None
    if tied:
        width, _, _ = tied_partition(rows, fit_tp, 0, grid.name)
        if grid.name == "E4M3" and "scale_group_k" in spec:
            dense_scale_groups(fields, columns, 1, platform=platform)
        for token in bindings or (platform,):
            route = pricing_backend(token)
            _require_tied_serving(family, width, columns, rates, route)
            if route != "cuda":
                continue
            if token is not None and int(token[3:]) < CUDA_PLUGIN_MIN_CAPABILITY:
                raise ValueError(
                    f"{owner}: CUDA tied_vocab requires sm_{CUDA_PLUGIN_MIN_CAPABILITY} or later, got {token!r}"
                )
            library = library_for(TIED_LIBRARY_FAMILY[family], token=token)
            if grid.name == "E4M3" and "scale_group_k" in spec and library != "e4m3mma":
                raise ValueError(
                    f"{owner}: CUDA E4M3 MX tied_vocab requires native_library 'e4m3mma', got {library!r}"
                )
        if platform is None and bindings and library is None:
            backend = pricing_backend(next(iter(bindings)))
    return EmbeddingPlan(grid, q256, recipe, structure, operator, backend, library,
                         weight_name=weight_name, owner=owner, platform=platform, activation_operators=bindings)


def plan_embed_placements(src, shards, config, placements, fit_tp, *, platform=None, embedding=None) -> dict:
    """Hold each placement to an input embedding table and price each host_pinned one per rank.

    A placement names a source table of ``vocab_size`` x ``hidden_size`` rows from the
    config, under any prefix, that is not an output head. ``host_pinned`` also needs an
    untied vocabulary and no unified-memory ``platform``. Returns ``{tensor: record}``.
    """
    if placements and embedding is not None:
        raise ValueError(f"{sorted(placements)}: a placement cannot combine with the quantized "
                         f"{embedding.structure} of {embedding.weight_name}")
    text = config.get("text_config", config)
    ties = [scope["tie_word_embeddings"] for scope in (config, text) if "tie_word_embeddings" in scope]
    records = {}
    for name, placement in sorted(placements.items()):
        sources = [shard for shard, names in shards.items() if name in names]
        if is_lm_head_weight(name) or len(sources) != 1:
            raise ValueError(f"{name}: a placement names one input embedding table, not an output head, "
                             f"in exactly one source shard (found {len(sources)})")
        with safe_open(str(src / sources[0]), framework="pt") as handle:
            table = handle.get_slice(name)
            header = {"dtype": table.get_dtype(), "shape": table.get_shape()}
        if header["shape"] != [text.get("vocab_size"), text.get("hidden_size")]:
            raise ValueError(f"{name}: shape {header['shape']} is not the input embedding table "
                             f"[vocab_size, hidden_size] = {[text.get('vocab_size'), text.get('hidden_size')]}")
        if placement == "host_pinned":
            require_untied_embedding(ties, name.removesuffix(".weight"))
            if is_unified_memory_platform(platform):
                raise ValueError(f"{name}: host_pinned frees no memory on unified-memory platform {platform!r}; "
                                 "plan placement device, or omit the placement")
            records[name] = host_pinned_record(name, header, fit_tp)
    return records


def encode_embedding(weight, plan, *, verify, fit_tp, stock_twin, input_global_scale=None, shared_tables=None):
    if isinstance(plan, Mcw1EmbeddingPlan):
        from .mcw1 import encode_mcw1

        scale = {key: plan.recipe[key] for key in ("target_bpw", "alpha") if key in plan.recipe}
        raw = encode_mcw1(weight, kind=plan.recipe["kind"], **mcw1_bands(plan.recipe), **scale)
        return pack_embedding(raw, plan, fit_tp=fit_tp, stock_twin=stock_twin)
    grid, q256, recipe = plan.grid, plan.q256, plan.recipe
    exported = encode_linear(weight.float(), grid=grid, q256=q256, name=plan.weight_name,
                             verify=verify, **_recipe_kwargs(recipe))
    return pack_embedding(exported, plan, fit_tp=fit_tp, stock_twin=stock_twin,
                          input_global_scale=input_global_scale, shared_tables=shared_tables)


def pack_embedding(exported, plan, *, fit_tp, stock_twin, verify_decode=False, input_global_scale=None,
                   shared_tables=None):
    """Frame the original unit and price its packed rows for each rank."""
    if isinstance(plan, Mcw1EmbeddingPlan):
        return _pack_mcw1(exported if isinstance(exported, bytes) else exported.blob, plan, fit_tp=fit_tp,
                          stock_twin=stock_twin, verify_decode=verify_decode)
    grid, q256, recipe = plan.grid, plan.q256, plan.recipe
    rows, columns = exported.rows, exported.columns
    role = "embed_tokens"
    meta = parse_unit_metadata(exported.blob)
    member = stored_unit(exported.blob, meta.body, shared_tables)
    blob = pack_fused([(role, rows, member)])
    activation = {}
    if plan.structure == STRUCTURE_TIED_VOCAB or plan.activation_operators:
        activation["activation_contract"] = plan.operator
    if plan.activation_operators:
        activation["activation_operators"] = plan.activation_operators
    scheme = dict(structure=plan.structure, tp_axis="column", family=family_for(grid), grid=grid.name,
                  q256=q256, body=recipe.body.name, plane=recipe.scale_plane.name,
                  rows=rows, columns=columns, roles=[[role, rows]], wire_bytes=len(blob), **activation)
    unit = dict(tensor=plan.weight_name, role=role, family=scheme["family"], grid=grid.name,
                q256=q256, rows=rows, cols=columns, wire_bytes=exported.exact_bytes,
                blob_bytes=len(member), wire_bpp=float(exported.bpp))
    if plan.structure == STRUCTURE_TIED_VOCAB:
        if plan.native_library is not None:
            scheme["native_library"] = plan.native_library
        validate_tessera_scheme(scheme, plan.owner, platform=plan.platform)
        if requires_input_global_scale(plan.operator) and plan.native_library is not None:
            if input_global_scale is None:
                raise ValueError(f"{plan.owner}: a CUDA W4A4 tied_vocab needs its calibrated input_global_scale")
            # The CUDA E2M1 role serves weight_global / input_global_scale as one FP32 ratio.
            static_global_ratio(meta.manifest.scale_plane.global_scale, input_global_scale, plan.owner)
        def price(start, stop):
            count = stop - start
            role = dict(rows=count, cols=columns, rates=meta.rates, window_bits=meta.manifest.window_bits,
                        tile_rows=None if is_rdna_pricing_backend(plan.backend) else 512, arity=grid.arity,
                        half=meta.manifest.geometry.half_weights)
            return dense_resident_bytes_resident_mode(
                scheme["family"], count, columns, native_roles=[role], backend=plan.backend,
                activation_contract=plan.operator, tied_vocab=True,
                native_library=plan.native_library if plan.backend == "cuda" else None)
    else:
        def price(start, stop):
            return EmbeddingLayout(meta, start, stop).resident_bytes()
    partitions = (embedding_partition(rows, fit_tp, rank) for rank in range(fit_tp))
    record = dict(structure=plan.structure, tp_axis=scheme["tp_axis"], family=scheme["family"], grid=grid.name,
                  q256=q256, roles=[unit], rows=rows, cols=columns, wire_bytes=exported.exact_bytes,
                  container_bytes=len(blob), resident_bytes_resident_mode=price(0, rows),
                  resident_bytes_by_rank=[price(start, stop) for _, start, stop in partitions], **activation)
    if plan.structure == STRUCTURE_TIED_VOCAB:
        unit["activation_contract"] = plan.operator
        record["checkpoint_tensor_bytes"] = len(blob) + (4 if requires_input_global_scale(plan.operator) else 0)
    decoded = read_unit_artifact(exported.blob) if stock_twin or verify_decode else None
    twin = decoded.to(torch.bfloat16) if stock_twin else None
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8), scheme, record, twin


def _pack_mcw1(raw, plan, *, fit_tp, stock_twin, verify_decode):
    """Frame one MCW1 unit and price each rank's ``O(1)`` row slice from its own tile headers.

    The price of each rank is read twice: from the written unit
    (``mcw1_slice_resident_bytes``) and from the pricing leaf with the carry
    payload the unit holds for those rows (``mcw1_rank_resident_bytes``). They
    are one formula, so a disagreement is a defect and refuses the write.
    """
    recipe, rows, columns = plan.recipe, plan.rows, plan.columns
    planes = parse_mcw1(raw, validate_carries=True)
    header = planes.header
    fields = dict(kind=header.kind, k_hot=header.k_hot, k_cold=header.k_cold, split_row=header.split_row)
    if (header.N, header.D, *fields.values()) != (rows, columns, *(recipe[key] for key in fields)):
        raise ValueError(f"{plan.weight_name}: the MCW1 unit is {header.N}x{header.D} {fields}; the plan needs "
                         f"{rows}x{columns} {({key: recipe[key] for key in fields})}")
    ranks = [embedding_partition(rows, fit_tp, rank)[1:] for rank in range(fit_tp)]
    carry = [mcw1_carry_payload_bytes(planes, start, stop) for start, stop in ranks]
    priced = mcw1_rank_resident_bytes(rows, columns, fit_tp, **fields,
                                      carry_blob_bytes_by_rank=carry if header.kind else None)
    written = [mcw1_slice_resident_bytes(planes, start, stop) for start, stop in ranks]
    if priced != written:
        raise ValueError(f"{plan.weight_name}: MCW1 priced {priced} B per rank and wrote {written} B")
    role = "embed_tokens"
    blob = pack_fused([(role, rows, raw)])
    scale = {key: recipe[key] for key in ("target_bpw", "alpha") if key in recipe}
    family = dict(family=TESSERA_MCW1, body=plan.body, **fields)
    scheme = dict(structure=STRUCTURE_EMBEDDING, tp_axis="column", **family, rows=rows, columns=columns,
                  roles=[[role, rows]], wire_bytes=len(blob))
    validate_tessera_scheme(scheme, plan.owner)
    unit = dict(tensor=plan.weight_name, role=role, **family, rows=rows, cols=columns, wire_bytes=len(raw),
                blob_bytes=len(raw), wire_bpp=8.0 * len(blob) / (rows * columns), **scale)
    record = dict(structure=STRUCTURE_EMBEDDING, tp_axis="column", **family, rows=rows, cols=columns,
                  wire_bytes=len(raw), container_bytes=len(blob),
                  resident_bytes_resident_mode=mcw1_slice_resident_bytes(planes, 0, rows),
                  resident_bytes_by_rank=priced, **({"carry_blob_bytes_by_rank": carry} if header.kind else {}),
                  **scale, roles=[unit])
    twin = None
    if stock_twin or verify_decode:
        from .mcw1 import decode_mcw1

        twin = decode_mcw1(planes)
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8), scheme, record, twin if stock_twin else None
