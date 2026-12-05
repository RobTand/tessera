"""Bind one LFM vocabulary shard to both vLLM vocabulary operations."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import torch

from ..checkpoint_files import source_inventory
from ..compact_prep import prepare_window_compact, prepare_window_lut_compact
from ..rdna_regdirect_launch import gather_pair
from ..lane_planes import require_no_post_decode_transforms
from ..metadata import FP8_T1_UNFLOORED, FP8_T2, requires_input_global_scale
from ..vocab_geometry import VOCAB_OWNER, require_tied_vocab, require_vocab_keys, tied_partition
from .embedding import check_global_ids
from . import rdna_target
from .short_conv_profile import install_short_conv_profile_output
from .storage import storage_identity
from .scheme import parse_compact_blob_for_scheme
from .telemetry import emit_route


@torch.library.custom_op("tessera::tied_vocab_unfloored_fp8", mutates_args=())
def _unfloored_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from ..rdna_quant import e4m3_per_row_unfloored_t2

    high, scale, _, _ = e4m3_per_row_unfloored_t2(x.resolve_neg().contiguous())
    return high, scale


@_unfloored_fp8.register_fake
def _unfloored_fp8_fake(x):
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty(x.shape[:1], dtype=torch.float32)


def require_tied_runtime(mode):
    from vllm.config import get_current_vllm_config_or_none

    current = get_current_vllm_config_or_none()
    model = getattr(current, "model_config", None)
    hf, text = getattr(model, "hf_config", None), getattr(model, "hf_text_config", None)
    require_tied_vocab(getattr(hf, "architectures", None),
                       [s.tie_word_embeddings for s in (hf, text) if hasattr(s, "tie_word_embeddings")])
    if mode != "resident" or getattr(getattr(current, "parallel_config", None), "pipeline_parallel_size", None) != 1:
        raise ValueError("tied_vocab needs resident mode and pipeline_parallel_size=1")
    return model


def prepare_tied_vocab(blob, scheme, cut, device, scale):
    rdna_target.require_rdna_device(device, VOCAB_OWNER)
    (name, wire), = parse_compact_blob_for_scheme(blob, scheme, VOCAB_OWNER, device=device)
    meta = wire.metadata
    require_no_post_decode_transforms(release_positions=meta.release_positions,
                                      diagonals=meta.has_diagonals, rotation=meta.rotation)
    if requires_input_global_scale(scheme["activation_contract"]):
        from .rdna_a4_dispatch import prepare_rdna_a4_dense
        unit = prepare_window_lut_compact(wire, rows=cut, device=device)
        return prepare_rdna_a4_dense([(name, unit)], device=device, input_global=scale, context=VOCAB_OWNER)
    from .rdna_window_dispatch import prepare_rdna_window_dense
    unit = prepare_window_compact(wire, rows=cut, device=device)
    return prepare_rdna_window_dense([(name, unit)], device=device, family=unit.family,
                                     two_term=scheme["activation_contract"] == FP8_T2, context=VOCAB_OWNER)


def build_tied_method(scheme, head, model):
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    if not isinstance(head, ParallelLMHead):
        raise ValueError("tied_vocab lm_head requires ParallelLMHead")
    head_id = id(head)
    rows, cols = scheme["rows"], scheme["columns"]
    text = getattr(model, "hf_text_config", None) or model.hf_config
    if (text.vocab_size, text.hidden_size) != (rows, cols):
        raise ValueError("tied_vocab requires matching configured vocab_size and hidden_size")
    fields = {"wire_bytes": (torch.uint8, (scheme["wire_bytes"],))}
    if requires_input_global_scale(scheme["activation_contract"]):
        fields["trellis_input_global_scale"] = (torch.float32, ())
    require_vocab_keys(source_inventory(Path(model.model)), [VOCAB_OWNER + "." + field for field in fields])

    def partition(layer):
        width, lo, hi = tied_partition(rows, layer.tp_size, layer.tp_rank, scheme["grid"])
        if (layer.embedding_dim != cols or rows != layer.num_embeddings or rows != layer.org_vocab_size
                or rows != layer.num_embeddings_padded or width != layer.num_embeddings_per_partition
                or (lo, hi) != (layer.shard_indices.org_vocab_start_index, layer.shard_indices.org_vocab_end_index)):
            raise ValueError("tied_vocab requires matching unpadded and unextended vocabulary partition")
        return lo, hi

    class TiedVocabularyMethod(QuantizeMethodBase):
        bound = False
        created = False

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, weight_loader, **kwargs):
            lo, hi = partition(layer)
            if (id(layer) != head_id or self.created or params_dtype != torch.bfloat16
                    or (input_size_per_partition, input_size, output_size) != (cols, cols, rows)
                    or output_partition_sizes != [hi - lo]):
                raise ValueError("tied_vocab needs one BF16 ParallelLMHead with matching partition sizes")
            self.created = True

        def tie_weights(self, layer, embed_tokens):
            if (self.bound or not self.created or id(layer) != head_id or getattr(layer, "bias", None) is not None
                    or not isinstance(embed_tokens, VocabParallelEmbedding) or isinstance(embed_tokens, ParallelLMHead)):
                raise ValueError("tied_vocab requires a single bound head and input embedding")
            cut = partition(layer)
            weight = embed_tokens._parameters.get("weight")
            if (partition(embed_tokens) != cut or weight is None or weight.dtype != torch.bfloat16
                    or weight.shape != (cut[1] - cut[0], cols)):
                raise ValueError("tied_vocab embedding weight or partition differs from head")
            self.loaded = set()
            load_lock = Lock()

            def register(name, dtype, shape):
                param = torch.nn.Parameter(torch.empty(shape, device=weight.device, dtype=dtype), requires_grad=False)
                def load(dest, value):
                    with load_lock:
                        if name in self.loaded:
                            raise ValueError(f"duplicate {VOCAB_OWNER}.{name}")
                        if dest is not getattr(embed_tokens, name, None) or value.dtype != dtype or value.shape != shape:
                            raise ValueError(f"{VOCAB_OWNER}.{name} needs {dtype} {shape}")
                        if name == "trellis_input_global_scale":
                            rdna_target.require_positive_global(value.item(), name)
                        dest.data.copy_(value)
                        self.loaded.add(name)
                param.weight_loader = load
                embed_tokens.register_parameter(name, param)
            for field, (dtype, shape) in fields.items():
                register(field, dtype, shape)
            del embed_tokens.weight
            embed_tokens.use_fused_embedding = False
            embed_tokens.quant_method = self
            embed_tokens.prefix = VOCAB_OWNER
            embed_tokens.register_forward_pre_hook(check_global_ids, with_kwargs=True)
            self.owner_id = id(embed_tokens)
            self.bound = True
            return embed_tokens

        def process_weights_after_loading(self, layer):
            if not self.bound or id(layer) != self.owner_id or hasattr(layer, "prepared"):
                raise ValueError("tied_vocab needs one preparation on the bound owner")
            missing = fields.keys() - self.loaded
            if missing:
                raise ValueError(f"missing vocabulary inputs {sorted(missing)}")
            wire = layer.wire_bytes
            scale = getattr(layer, "trellis_input_global_scale", None)
            layer.prepared = prepare_tied_vocab(wire.detach().cpu().numpy().tobytes(), scheme,
                                                partition(layer), wire.device, None if scale is None else scale.item())
            layer.tied_storage_id = storage_identity(layer.prepared.named_tensors())
            for field in fields:
                delattr(layer, field)
            if scheme["activation_contract"] in (FP8_T1_UNFLOORED, FP8_T2):
                install_short_conv_profile_output()

        def resident_tensors(self, layer):
            return layer.prepared.named_tensors()

        def record(self, layer, prepared, kind, pair):
            emit_route(layer, kind=kind, policy=scheme["family"] + ":resident",
                       contract=scheme["activation_contract"], symbol=pair[0], decoder=pair[1],
                       prepared=prepared)

        def embedding(self, layer, input_):
            prepared = layer.prepared
            result = prepared.gather(input_)
            if input_.numel():
                self.record(layer, prepared, "tied_vocab_gather", gather_pair(scheme["grid"]))
            return result

        def apply(self, layer, x, bias=None):
            prepared = layer.prepared
            if x.ndim != 2 or int(x.shape[1]) != cols or x.dtype != torch.bfloat16 or x.device != prepared.device:
                raise ValueError(
                    f"{VOCAB_OWNER} projection expects BF16 [M, {cols}] on {prepared.device}, "
                    f"got {x.dtype} {tuple(x.shape)} on {x.device}"
                )
            if scheme["activation_contract"] == FP8_T1_UNFLOORED and x.shape[0]:
                codes, scales = _unfloored_fp8(x)
                result = prepared.apply(codes, a_scale=scales)
            else:
                result = prepared.apply(x)
            if bias is not None:
                result = result + bias
            if x.shape[0]:
                self.record(layer, prepared, "tied_vocab_projection", prepared.launch_pair)
            return result

    return TiedVocabularyMethod()
