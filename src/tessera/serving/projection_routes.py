"""Selective construction routes and adapters for direct weight consumers.

A BF16 module keeps its stock constructor and method. An explicit Tessera
selection can supply the quantization config that the model omits.

The indexer retains only its FP32 head-weight cache. MLA retains a BF16 matrix
for the stock split helper. The producer metadata owner prices those same tensors.
This module imports neither torch nor vLLM when a producer reads that rule.
"""
from __future__ import annotations

import functools
import importlib
import inspect
from types import MethodType

from .. import metadata
from ..structure import STRUCTURE_EMBEDDING

_MTP_DRAFT_ARCHITECTURES = frozenset(("Glm5NextMTPModel", "Qwen4ExpMTP"))


def _is_mtp_draft_model_config(vllm_config) -> bool:
    """Whether ``vllm_config`` is constructing an MTP draft model rather than the target."""
    model = getattr(vllm_config, "model_config", None)
    speculative = getattr(vllm_config, "speculative_config", None)
    draft = getattr(speculative, "draft_model_config", None)
    if draft is not None and draft is model:
        return True
    architectures = getattr(getattr(model, "hf_config", None), "architectures", None)
    if not isinstance(architectures, (list, tuple)):
        return False
    if any(arch in _MTP_DRAFT_ARCHITECTURES for arch in architectures):
        return True
    draft_architectures = getattr(getattr(draft, "hf_config", None), "architectures", None)
    return bool(
        getattr(speculative, "method", None) == "mtp"
        and isinstance(draft_architectures, (list, tuple))
        and draft_architectures
        and list(architectures) == list(draft_architectures)
    )


def _selected_config(prefix, config_type):
    from vllm.config import get_current_vllm_config_or_none

    current = get_current_vllm_config_or_none()
    quant = getattr(current, "quant_config", None)
    if not isinstance(quant, config_type):
        return None
    lookup, targets, _ignored = quant._module_lookup(prefix)
    return quant if lookup in targets else None


def _selected_embedding_target(prefix, num_embeddings, embedding_dim, org_num_embeddings,
                               config_type, given=None):
    """The ``(quant_config, prefix)`` an input embedding constructor takes, or ``(None, None)``.

    ``given`` is a Tessera config the constructor already passes with no prefix;
    it takes the one declared embedding_gather target of its geometry.
    """
    from vllm.config import get_current_vllm_config_or_none

    current = get_current_vllm_config_or_none()
    quant = getattr(current, "quant_config", None) if given is None else given
    if not isinstance(quant, config_type) or given is not None and getattr(current, "quant_config", given) is not given:
        return None, None
    # Never hijack an MTP draft's VocabParallelEmbedding: target sharing owns it.
    if _is_mtp_draft_model_config(current):
        return None, None
    claimed = getattr(quant, "_tessera_claimed_embeddings", None)
    if claimed is None:
        claimed = set()
        setattr(quant, "_tessera_claimed_embeddings", claimed)
    if prefix:
        lookup, targets, _ignored = quant._module_lookup(prefix)
        scheme = targets.get(lookup) if isinstance(targets, dict) else None
        if isinstance(scheme, dict) and scheme.get("structure") == STRUCTURE_EMBEDDING:
            claimed.add(lookup)
            return quant, prefix
        return None, None
    # Anonymous VocabParallelEmbedding(vocab_size, hidden_size) with prefix=""
    # (e.g. Qwen4ExpModel): match only when the config declares one unique
    # embedding_gather target with exact (rows, columns), and claim it once.
    target_scheme = getattr(quant, "target_scheme", None)
    if not isinstance(target_scheme, dict):
        return None, None
    candidates = [
        (name, scheme) for name, scheme in target_scheme.items()
        if isinstance(scheme, dict) and scheme.get("structure") == STRUCTURE_EMBEDDING
    ]
    if len(candidates) != 1:
        return None, None
    declared_prefix, scheme = candidates[0]
    rows = num_embeddings if org_num_embeddings is None else org_num_embeddings
    if rows != scheme.get("rows") or embedding_dim != scheme.get("columns"):
        return None, None
    if declared_prefix in claimed:
        return None, None
    claimed.add(declared_prefix)
    return quant, declared_prefix


def _install_embedding(config_type: type) -> None:
    """Offer explicit embedding_gather targets when VocabParallelEmbedding omits quant_config."""
    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )
    except ImportError:
        return
    original = VocabParallelEmbedding.__init__
    if getattr(original, "_tessera_embedding_routes", False):
        return
    signature = inspect.signature(original)
    if not {"num_embeddings", "embedding_dim", "quant_config", "prefix"}.issubset(signature.parameters):
        return

    @functools.wraps(original)
    def construct(self, *args, **kwargs):
        if not isinstance(self, ParallelLMHead):
            bound = signature.bind(self, *args, **kwargs)
            given = bound.arguments.get("quant_config")
            if given is None or isinstance(given, config_type) and not bound.arguments.get("prefix", ""):
                quant, resolved_prefix = _selected_embedding_target(
                    bound.arguments.get("prefix", ""),
                    bound.arguments.get("num_embeddings"),
                    bound.arguments.get("embedding_dim"),
                    bound.arguments.get("org_num_embeddings"),
                    config_type, given,
                )
                if quant is not None:
                    bound.arguments["quant_config"] = quant
                    bound.arguments["prefix"] = resolved_prefix
            return original(*bound.args, **bound.kwargs)
        return original(self, *args, **kwargs)

    construct._tessera_embedding_routes = True
    VocabParallelEmbedding.__init__ = construct


def install(config_type: type) -> None:
    """Offer only explicit Tessera targets when a Linear or input embedding has no quant_config."""
    from vllm.model_executor.layers.linear import LinearBase

    original = LinearBase.__init__
    if not getattr(original, "_tessera_projection_routes", False):
        signature = inspect.signature(original)
        if not {"quant_config", "prefix"}.issubset(signature.parameters):
            raise TypeError("LinearBase must declare quant_config and prefix for projection routes")

        @functools.wraps(original)
        def construct(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            if bound.arguments.get("quant_config") is None:
                quant = _selected_config(bound.arguments.get("prefix", ""), config_type)
                if quant is not None:
                    bound.arguments["quant_config"] = quant
            return original(*bound.args, **bound.kwargs)

        construct._tessera_projection_routes = True
        LinearBase.__init__ = construct

    _install_embedding(config_type)


def _window_weight(bundle, dtype):
    """Decode raw values and apply the FP32 scale before the cache cast."""
    import dataclasses
    import torch

    if bundle.family == "e4m3":
        from .e4m3_prefill import _decode_role

        values = _decode_role(bundle, chunk=1024)
        return (values.float() * bundle.scale[:, None]).to(dtype)
    if bundle.family != "value":
        raise ValueError(f"a direct BF16 consumer needs value weights, not {bundle.family!r}")
    raw = (bundle.with_unit_scale() if hasattr(bundle, "with_unit_scale")
           else dataclasses.replace(bundle, scale=torch.ones_like(bundle.scale)))
    columns = int(bundle.cols)
    result = torch.empty(int(bundle.rows), columns, device=bundle.scale.device, dtype=dtype)
    for lo in range(0, columns, 1024):
        hi = min(columns, lo + 1024)
        eye = torch.zeros(hi - lo, columns, dtype=torch.bfloat16, device=result.device)
        eye[:, lo:hi].fill_diagonal_(1.0)
        result[:, lo:hi] = raw(eye).t().float() * bundle.scale[:, None]
    return result


def _target_device(layer, fallback):
    """The device of the prepared roles; the route can move a host wire there."""
    roles = getattr(layer, "tessera_a4_roles", None)
    if hasattr(roles, "device"):
        return roles.device
    return roles[0].words.device if roles else fallback


def _wire_weights(wire, plan, device, *, shared_tables=None):
    """Decode the rank-local roles of a route-validated wire with the core codec, by name."""
    from ..decode import reconstruct_unit
    from ..fused_frame import parse_fused
    from ..unit_codec import parse_unit_artifact

    weights = {}
    for member in parse_fused(wire.cpu().numpy().tobytes()):
        parsed = parse_unit_artifact(member.blob, shared_tables=shared_tables)
        cut = plan.role(member.name)
        weight = reconstruct_unit(parsed.unit, parsed.forests, parsed.code)
        if plan.axis is not None:
            weight = weight.narrow(0 if plan.axis == "row" else 1, cut.lo, cut.hi - cut.lo)
        weights[member.name] = weight.to(device)
    return weights


def _prepare_direct_weight(layer, prefix, consumer, roles, wire):
    import torch

    def role_weight(index, dtype):
        if wire is not None:
            name = roles[index][0]
            if name not in wire:
                raise ValueError(f"{prefix}: the {consumer} direct consumer needs the role {name!r}, "
                                 f"and the wire holds only {sorted(wire)}")
            return wire[name].to(dtype)
        native = getattr(layer, "tessera_native", None)
        if native is None:
            raise ValueError(f"{prefix}: the {consumer} direct consumer reads the prepared "
                             "tessera_native roles, and this layer has none")
        return _window_weight(native.role_bundles[index], dtype)

    if consumer == "indexer":
        index = next(i for i, (name, _size) in enumerate(roles) if name == "weights_proj")
        # This buffer and the stock indexer's cache share the same storage.
        tail = role_weight(index, torch.float32).t().contiguous()
        layer.register_buffer("tessera_indexer_weights", tail, persistent=False)
    else:
        parts = [role_weight(index, torch.bfloat16) for index in range(len(roles))]
        weight = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        layer.register_buffer("tessera_projection_weight", weight, persistent=False)


def _install_indexer() -> None:
    module = importlib.import_module("vllm.models.glm5next.common.attention")
    indexer = module.Indexer
    original = indexer.forward
    if getattr(original, "_tessera_projection_routes", False):
        return

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        tail = getattr(self.wk_weights_proj, "tessera_indexer_weights", None)
        if tail is not None and self._wp_fp32 is None:
            self._wp_fp32 = tail
        return original(self, *args, **kwargs)

    forward._tessera_projection_routes = True
    indexer.forward = forward


def _install_mla() -> None:
    utils = importlib.import_module("vllm.model_executor.layers.quantization.utils.quant_utils")
    mla = importlib.import_module("vllm.model_executor.layers.attention.mla_attention")
    original = utils.get_and_maybe_dequant_weights
    if getattr(original, "_tessera_projection_routes", False):
        return

    @functools.wraps(original)
    def weight(layer, *args, **kwargs):
        base = layer
        while hasattr(base, "base_layer") and hasattr(base.base_layer, "quant_method"):
            base = base.base_layer
        decoded = getattr(base, "tessera_projection_weight", None)
        if decoded is None:
            return original(layer, *args, **kwargs)
        import torch

        dtype = args[0] if args else kwargs.get("out_dtype", torch.float32)
        return decoded.to(dtype)

    weight._tessera_projection_routes = True
    utils.get_and_maybe_dequant_weights = weight
    mla.get_and_maybe_dequant_weights = weight


def adapt_method(method, scheme, prefix, layer):
    """Compose a dense method with the adapter its direct consumer requires."""
    consumer = metadata._direct_consumer_kind(prefix)
    if consumer is None:
        return method
    roles = tuple((name, int(size)) for name, size in scheme["roles"])
    metadata.direct_consumer_resident_bytes(prefix, scheme["family"], scheme["rows"],
                                   scheme["columns"], roles)
    if consumer == "indexer":
        _install_indexer()
    else:
        _install_mla()
    original = method.process_weights_after_loading

    def prepare(_method, loaded_layer):
        from ..shared_alphabet import checkpoint_shared_tables

        # The NVFP4 route keeps no decodable bundle, so the wire it validates and drops is decoded here.
        nvfp4 = scheme["family"] == metadata.TESSERA_NVFP4
        wire = getattr(loaded_layer, "wire_bytes", None) if nvfp4 else None
        if nvfp4 and wire is None:
            raise ValueError(f"{prefix}: the {consumer} direct consumer needs the loaded NVFP4 "
                             "wire_bytes, and this layer has none")
        original(loaded_layer)
        if wire is not None:
            wire = _wire_weights(wire.detach(), loaded_layer.tessera_shard_plan,
                                 _target_device(loaded_layer, wire.device),
                                 shared_tables=checkpoint_shared_tables())
        _prepare_direct_weight(loaded_layer, prefix, consumer, roles, wire)

    method.process_weights_after_loading = MethodType(prepare, method)
    return method
