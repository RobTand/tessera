"""Gather vocabulary rows from a rank-local packed WINDOW stream or MCW1 row slice."""
from __future__ import annotations

import torch

from ..compact_prep import _nibble_at, _window_codes, _window_cut_state, gather_packed_fields
from ..embedding_layout import EmbeddingLayout
from ..vocab_geometry import embedding_partition, require_untied_embedding
from .._encode_tables import grid_vector_table
from ..planes import PlaneKind
from ..wire import scales_from_lut, unpack_fp16
from .row_gather import MCW1EmbeddingShard as MCW1EmbeddingShard, prepare_mcw1_embedding, require_token_ids
from .scheme import STRUCTURE_EMBEDDING, checkpoint_shared_tables, parse_compact_blob_for_scheme


def check_global_ids(module, args, kwargs):
    ids = args[0] if args else kwargs["input_"]
    require_token_ids(ids, module.org_vocab_size)
    if ids.is_neg():
        # vLLM's compiled TP mask reads physical storage.
        resolved = ids.resolve_neg()
        if args:
            return (resolved, *args[1:]), kwargs
        return args, dict(kwargs, input_=resolved)


class EmbeddingShard(torch.nn.Module):
    def __init__(self, meta, start, stop, device, dtype):
        super().__init__()
        layout = EmbeddingLayout(meta, start, stop)
        self.rows, self.columns = stop - start, meta.columns
        self.dtype = dtype
        self.arity, self.phase = meta.grid.arity, start % meta.grid.arity
        self.bits = meta.manifest.window_bits
        self.half = meta.manifest.geometry.half_weights
        if not self.rows:
            return

        def keep(name, tensor):
            self.register_buffer(name, tensor.to(device), persistent=False)

        incoming = _window_cut_state(meta, start - self.phase, 0, meta.columns, "cpu").tolist()
        source = memoryview(meta.chunks[PlaneKind.BODY])
        body = bytearray()
        offsets = []
        for state, (rate, begin, end) in zip(incoming, layout.column_ranges()):
            byte, shift = divmod(begin, 8)
            offsets.append(len(body) * 8 + 16 + shift + rate - self.bits)
            # Join the incoming state to the first local code at its bit offset.
            low_bits = 8 - shift
            header = (state << low_bits) | (source[byte] & ((1 << low_bits) - 1))
            body.extend(header.to_bytes(3, "big"))
            body.extend(source[byte + 1:(end + 7) // 8])
        keep("body", torch.frombuffer(body, dtype=torch.uint8))
        keep("offsets", torch.tensor(offsets, dtype=torch.int64))
        keep("rates", torch.tensor(meta.rates, dtype=torch.uint8))
        codes = _window_codes(meta).long()
        keep("table", grid_vector_table(meta.grid)[codes])
        scale = meta.manifest.scale_plane
        if self.arity == 1:
            raw = meta.chunks[PlaneKind.DIAG_SV][2 * start:2 * stop]
            keep("scales", unpack_fp16(raw, self.rows).float() * float(scale.global_scale))
        else:
            first, last = layout.scale_range()
            self.nibble_offset = first % 2
            raw = meta.chunks[PlaneKind.SCALE_REFINE][first // 2:(last + 1) // 2]
            keep("nibbles", torch.frombuffer(bytearray(raw), dtype=torch.uint8))
            keep("scales", scales_from_lut(torch.arange(len(scale.table)), meta.scale_lut,
                                          float(scale.global_scale)))
            groups = self.columns // self.half
            keep("group_offsets", torch.arange(groups, dtype=torch.int64) + self.nibble_offset)

    def forward(self, ids):
        require_token_ids(ids, self.rows)
        if not self.rows:
            return ids.new_zeros((*ids.shape, self.columns), dtype=self.dtype)
        rows = ids.long().resolve_neg().reshape(-1, 1)
        steps = (rows + self.phase) // self.arity
        states = gather_packed_fields(self.body, self.offsets + steps * self.rates, self.bits)
        if self.arity == 1:
            values = self.table[:, 0][states] * self.scales[rows]
        else:
            values = self.table[states, (rows + self.phase) % self.arity]
            groups = self.group_offsets.numel()
            positions = rows * groups + self.group_offsets
            scales = self.scales[_nibble_at(self.nibbles, positions)]
            values = (values.reshape(-1, groups, self.half) * scales.unsqueeze(-1))
        return values.reshape(*ids.shape, self.columns).to(self.dtype)


def prepare_embedding(blob, scheme, target, start, stop, device, dtype, *, shared_tables=None):
    if scheme.get("structure") != STRUCTURE_EMBEDDING:
        raise ValueError(f"{target}: requires an {STRUCTURE_EMBEDDING} declaration")
    (_, wire), = parse_compact_blob_for_scheme(blob, scheme, target, device="cpu", shared_tables=shared_tables)
    return EmbeddingShard(wire.metadata, start, stop, device, dtype)


def build_embedding_method(scheme, prefix, layer, mode):
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    from .telemetry import emit_route

    model = getattr(get_current_vllm_config_or_none(), "model_config", None)
    scopes = (getattr(model, "hf_config", None), getattr(model, "hf_text_config", None))
    require_untied_embedding([c.tie_word_embeddings for c in scopes if hasattr(c, "tie_word_embeddings")],
                             prefix)
    if layer.org_vocab_size != layer.num_embeddings or layer.org_vocab_size != scheme["rows"]:
        raise ValueError(f"{prefix}: declared vocabulary must match org_vocab_size without added tokens")
    if layer.embedding_dim != scheme["columns"]:
        raise ValueError(f"{prefix}: embedding_dim differs from declared columns")
    width, start, stop = embedding_partition(layer.org_vocab_size, layer.tp_size, layer.tp_rank)
    indices = layer.shard_indices
    if (layer.num_embeddings_padded != width * layer.tp_size or layer.num_embeddings_per_partition != width
            or (indices.org_vocab_start_index, indices.org_vocab_end_index) != (start, stop)):
        raise ValueError(f"{prefix}: padded vocabulary partition differs from the priced rank geometry")
    layer.prefix = prefix
    mcw1 = scheme.get("body") == "MCW1"

    class TesseraEmbeddingMethod(QuantizeMethodBase):
        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, weight_loader, **kwargs):
            if (input_size_per_partition != input_size or input_size != scheme["columns"]
                    or output_partition_sizes != [layer.num_embeddings_per_partition]
                    or output_size != layer.num_embeddings_padded):
                raise ValueError(f"{prefix}: incompatible vocabulary partition geometry")
            if mcw1 and params_dtype != torch.bfloat16:
                raise ValueError(f"{prefix}: MCW1 decodes to bfloat16 rows (WIRE.md A4); params_dtype is {params_dtype}")
            self.dtype = params_dtype
            wire = torch.nn.Parameter(torch.empty(scheme["wire_bytes"], dtype=torch.uint8),
                                      requires_grad=False)
            wire.weight_loader = weight_loader
            layer.register_parameter("wire_bytes", wire)
            # TP masking maps every nonlocal ID to zero. Validate the global ID first.
            layer.register_forward_pre_hook(check_global_ids, with_kwargs=True)

        def process_weights_after_loading(self, layer):
            wire = layer.wire_bytes
            blob = wire.detach().cpu().numpy().tobytes()
            layer.gather = (prepare_mcw1_embedding(blob, scheme, prefix, start, stop, wire.device, self.dtype)
                            if mcw1 else prepare_embedding(blob, scheme, prefix, start, stop, wire.device,
                                                           self.dtype, shared_tables=checkpoint_shared_tables()))
            del layer.wire_bytes

        def resident_tensors(self, layer):
            return layer.gather.named_buffers()

        def embedding(self, layer, input_):
            if layer.gather.rows == 0:
                return input_.new_zeros((*input_.shape, scheme["columns"]), dtype=self.dtype)
            output = layer.gather(input_)
            emit_route(layer, kind=STRUCTURE_EMBEDDING, policy=f"{scheme['family']}:{mode}",
                       symbol="MCW1Embedding.forward" if mcw1 else "EmbeddingShard.forward",
                       decoder=layer.gather.decoder if mcw1 else "packed_window_gather")
            return output

        def apply(self, layer, x, bias=None):
            raise ValueError(f"{prefix}: embedding_gather cannot project a tied output head")

    return TesseraEmbeddingMethod()
