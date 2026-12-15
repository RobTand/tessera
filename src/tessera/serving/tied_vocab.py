"""Bind one LFM vocabulary shard to both vLLM vocabulary operations."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import torch

from ..checkpoint_files import source_inventory
from ..compact_prep import prepare_window_compact, prepare_window_lut_compact
from ..e2m1_scale_groups import e2m1_plane_half
from ..lane_planes import require_no_post_decode_transforms
from ..metadata import FP8_T1_UNFLOORED, FP8_T2, requires_input_global_scale
from ..rdna_regdirect_launch import gather_pair
from ..vocab_gather import fused_window_states, gather_rows, validate_fused_gather_metadata
from ..vocab_geometry import VOCAB_OWNER, require_tied_vocab, require_vocab_keys, tied_partition
from .embedding import check_global_ids
from . import rdna_target
from .short_conv_profile import install_short_conv_profile_output
from .storage import storage_identity
from .scheme import checkpoint_shared_tables, parse_compact_blob_for_scheme
from .telemetry import emit_route

FUSED_GATHER_SYMBOL = "tessera::fused_window_gather"
FUSED_GATHER_E2M1_SYMBOL = "tessera::fused_window_gather_e2m1"


def cuda_tied_pairs(library: str, *, two_term: bool = False):
    """The ``(gather, projection)`` launch pairs a CUDA tied vocabulary on ``library`` stamps."""
    if library == "e2m1":
        from .nvfp4_route import GEMM_SYMBOL
        from .telemetry import DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1

        return ((FUSED_GATHER_E2M1_SYMBOL, "native_fused_window_gather_e2m1"),
                (GEMM_SYMBOL, DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1))
    from .native_window import (FUSED_WINDOW_DENSE_LIBRARY_DECODER, FUSED_WINDOW_DENSE_SYMBOL,
                                FUSED_WINDOW_DENSE_T2_LIBRARY_DECODER, FUSED_WINDOW_DENSE_T2_SYMBOL)

    projection = ((FUSED_WINDOW_DENSE_T2_SYMBOL, FUSED_WINDOW_DENSE_T2_LIBRARY_DECODER[library]) if two_term
                  else (FUSED_WINDOW_DENSE_SYMBOL, FUSED_WINDOW_DENSE_LIBRARY_DECODER[library]))
    return (FUSED_GATHER_SYMBOL, "native_fused_window_gather_" + library), projection


def tied_launch_pairs(scheme, platform: str) -> dict:
    """The ``(symbol, decoder)`` pair each tied_vocab operation stamps on ``platform``, by route kind.

    RDNA reads the register-direct tables and prices no library. CUDA reads the priced
    ``native_library``, which must be a library of the grid's family.
    """
    grid, library, rdna = scheme["grid"], scheme.get("native_library"), platform.startswith("gfx")
    two_term = scheme["activation_contract"] == FP8_T2
    if rdna == (library is not None):
        raise ValueError(f"{VOCAB_OWNER}: tied_vocab is priced for {'CUDA' if library else 'RDNA'}, "
                         f"but the platform is {platform}")
    family = {"BF16": "value", "E4M3": "e4m3", "E2M1x2": "e2m1"}[grid]
    if rdna:
        pairs = gather_pair(grid), rdna_target.rdna_launch_pair(family, structure="dense", two_term=two_term)
    else:
        from ..routed_fused import LIBRARIES

        libraries = ["e2m1"] if family == "e2m1" else sorted(k for k, (_, f, _) in LIBRARIES.items() if f == family)
        if library not in libraries:
            raise ValueError(f"{VOCAB_OWNER}: a CUDA {grid} tied_vocab needs native_library in {libraries}, "
                             f"got {library!r}")
        pairs = cuda_tied_pairs(library, two_term=two_term)
    return dict(zip(("tied_vocab_gather", "tied_vocab_projection"), pairs))


@torch.library.custom_op("tessera::tied_vocab_unfloored_fp8", mutates_args=())
def _unfloored_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.resolve_neg().contiguous()
    if torch.version.hip:
        from ..rdna_quant import e4m3_per_row_unfloored_t2

        high, scale, _, _ = e4m3_per_row_unfloored_t2(x)
        return high, scale
    from ..routed_fused import quantize_e4m3_two_term_packed

    codes, scales = quantize_e4m3_two_term_packed(x)
    return codes[0], scales[0]


@_unfloored_fp8.register_fake
def _unfloored_fp8_fake(x):
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty(x.shape[:1], dtype=torch.float32)


def _gather_ext(device, library):
    """Resolve the same gather library at preparation and execution."""
    from .. import routed_fused as rf
    if library == "e2m1":
        from ..routed_fused_e2m1 import _ext
        return rf.load_for_device(device, _ext)
    return rf.load_for_device(device, rf._ext, library)


def _gather_columns(ids, words, table, init, has_init, wscale, runs, bdesc, rows, tile_words, library):
    """The role's columns, and the MX scale shift when ``wscale`` is a UE8M0 ``[rows, K_blocks]`` plane."""
    from ..routed_fused import LIBRARIES, TABLE_ENTRIES, _mx_shift_for_width, library_mma8

    if library not in LIBRARIES:
        raise ValueError(f"CUDA gather library must be one of {sorted(LIBRARIES)}, got {library!r}")
    table_dtype = torch.uint8 if library_mma8(library) else torch.int16
    mx = isinstance(wscale, torch.Tensor) and wscale.dtype == torch.uint8
    blocks = wscale.shape[-1] if mx and wscale.ndim == 2 else 0
    scale = ("wscale", wscale, (rows, blocks), torch.uint8) if mx else ("wscale", wscale, (1, rows), torch.float32)
    cols = validate_fused_gather_metadata(
        ids, rows, tile_words, words, init, has_init, runs, bdesc,
        lambda cols: [("table", table, (1, TABLE_ENTRIES), table_dtype), scale])
    if not mx:
        return cols, None
    if library != "e4m3mma" or not blocks or cols % blocks:
        raise ValueError(f"CUDA MX gather needs e4m3mma and whole UE8M0 blocks per row, got {library!r} "
                         f"and {blocks} blocks for {cols} columns")
    return cols, _mx_shift_for_width(cols, cols // blocks)


@torch.library.custom_op(FUSED_GATHER_SYMBOL, mutates_args=())
def _fused_gather(ids: torch.Tensor, words: torch.Tensor, table: torch.Tensor, init: torch.Tensor,
                  has_init: torch.Tensor, wscale: torch.Tensor, runs: torch.Tensor, bdesc: torch.Tensor,
                  rows: int, tile_words: int, library: str) -> torch.Tensor:
    """BF16 rows ``ids`` of one dense role from the planes ``routed_fused.dense_forward`` reads.

    Each value is the table entry times the row scale, rounded once to BF16; an ID outside
    ``[0, rows)`` gives a zero row and reads no plane.  One launch, no host synchronisation.
    """
    from ..routed_fused import library_mma8
    from ..wire import mx_scales_from_plane

    cols, shift = _gather_columns(ids, words, table, init, has_init, wscale, runs, bdesc, rows, tile_words, library)

    def native(flat, out):
        if shift is None:
            _gather_ext(words.device, library).dense_gather(
                flat, out, words, table, init, has_init, wscale, runs, bdesc, rows, tile_words)
        else:
            _gather_ext(words.device, library).dense_gather_mx(
                flat, out, words, table, init, has_init, wscale, runs, bdesc, rows, tile_words, shift)

    def reference(_tiles, index):
        view = torch.float8_e4m3fn if library_mma8(library) else torch.float16 if library == "e4m3" else torch.bfloat16
        states = fused_window_states(words, init, has_init, runs, bdesc, tile_words, index)
        scale = (wscale.reshape(-1)[index, None] if shift is None
                 else mx_scales_from_plane(wscale[index]).repeat_interleave(32 << shift, dim=-1))
        return table.reshape(-1).view(view).float()[states] * scale

    return gather_rows(ids, rows, cols, native, reference)


@_fused_gather.register_fake
def _fused_gather_fake(ids, words, table, init, has_init, wscale, runs, bdesc, rows, tile_words, library):
    cols, _ = _gather_columns(ids, words, table, init, has_init, wscale, runs, bdesc, rows, tile_words, library)
    return ids.new_empty((*ids.shape, cols), dtype=torch.bfloat16)


def _gather_columns_e2m1(ids, words, codes, init, has_init, plane, lut, weight_global, runs, desc, rows, tile_words):
    from ..routed_fused import TABLE_ENTRIES

    cols = validate_fused_gather_metadata(
        ids, rows, tile_words, words, init, has_init, runs, desc,
        lambda cols: [("codes", codes, (1, TABLE_ENTRIES), torch.uint8),
                      ("plane", plane, (1, plane.numel()), torch.uint8), ("lut", lut, (1, 16), torch.uint8),
                      ("weight_global", weight_global, (1,), torch.float32)], e2m1=True)
    return cols, e2m1_plane_half(rows, cols, plane)


@torch.library.custom_op(FUSED_GATHER_E2M1_SYMBOL, mutates_args=())
def _fused_gather_e2m1(ids: torch.Tensor, words: torch.Tensor, codes: torch.Tensor, init: torch.Tensor,
                       has_init: torch.Tensor, plane: torch.Tensor, lut: torch.Tensor, weight_global: torch.Tensor,
                       runs: torch.Tensor, desc: torch.Tensor, rows: int, tile_words: int) -> torch.Tensor:
    """BF16 rows ``ids`` of one dense E2M1 role from the planes ``routed_fused_e2m1.dense_forward`` reads.

    Apply the global last if the scale product overflows. Round once to BF16.
    An ID outside ``[0, rows)`` gives a zero row and reads no plane.
    """
    from ..alphabet import E2M1_VALUES

    cols, half = _gather_columns_e2m1(ids, words, codes, init, has_init, plane, lut, weight_global, runs, desc,
                                     rows, tile_words)

    def native(flat, out):
        _gather_ext(words.device, "e2m1").dense_gather_fp4(
            flat, out, words, codes, init, has_init, plane, lut, weight_global, runs, desc, rows, tile_words,
            half.bit_length() - 5)

    def reference(_tiles, index):
        odd = (index % 2 == 1)[:, None]
        code = codes.reshape(-1)[fused_window_states(words, init, has_init, runs, desc, tile_words, index // 2)].long()
        group = plane.reshape(-1)[(torch.arange(cols) // half) * (rows // 2) + index[:, None] // 2].long()
        group = lut.reshape(-1).view(torch.float8_e4m3fn).float()[torch.where(odd, group & 15, group >> 4)]
        value = torch.tensor(E2M1_VALUES)[torch.where(odd, code & 15, code >> 4)]
        scale = group * weight_global
        return torch.where(scale.isinf(), (value * group) * weight_global, value * scale)

    return gather_rows(ids, rows, cols, native, reference)


@_fused_gather_e2m1.register_fake
def _fused_gather_e2m1_fake(ids, words, codes, init, has_init, plane, lut, weight_global, runs, desc, rows, tile_words):
    cols, _ = _gather_columns_e2m1(ids, words, codes, init, has_init, plane, lut, weight_global, runs, desc,
                                    rows, tile_words)
    return ids.new_empty((*ids.shape, cols), dtype=torch.bfloat16)


class FusedVocabulary:
    """One shard of a tied BF16 or E4M3 vocabulary on CUDA: one fused dense role, one allocation.

    ``apply`` is ``tessera::fused_window_dense`` (``_t2`` for two-term FP8) and ``gather`` reads the
    same planes.  The role keeps no Triton plane and the module no second row scale.
    """

    def __init__(self, role, *, two_term: bool):
        self.role, self.two_term = role, two_term

    @property
    def device(self):
        return self.role.words.device

    @property
    def gather_pair(self):
        return cuda_tied_pairs(self.role.library, two_term=self.two_term)[0]

    @property
    def launch_pair(self):
        return cuda_tied_pairs(self.role.library, two_term=self.two_term)[1]

    def named_tensors(self):
        yield from self.role.named_tensors()

    def packed_bytes(self):
        return sum(t.numel() * t.element_size() for _, t in self.named_tensors())

    def gather(self, ids):
        r = self.role
        return _fused_gather(ids, r.words, r.table16, r.init, r.has_init, r.wscale, r.runs, r.bdesc,
                             r.rows, r.tile_words, r.library)

    def apply(self, x, a_scale=None):
        from .native_window import _fused_window_dense, _fused_window_dense_t2

        r = self.role
        quantized = a_scale is not None
        if (x.ndim != 2 or int(x.shape[1]) != r.cols or x.device != self.device
                or x.dtype != (torch.float8_e4m3fn if quantized else torch.bfloat16)
                or (quantized and (not r.fp8 or self.two_term or a_scale.dtype != torch.float32
                                   or a_scale.numel() != x.shape[0]))):
            raise ValueError(f"{VOCAB_OWNER} {r.library} projection expects BF16 x (one-term E4M3: E4M3 x and "
                             f"FP32 [M] a_scale) [M, {r.cols}] on {self.device}, got {x.dtype} {tuple(x.shape)}")
        if not x.shape[0]:
            return x.new_empty((0, r.rows), dtype=torch.bfloat16)
        if quantized != (r.fp8 and not self.two_term):
            raise ValueError(f"{VOCAB_OWNER} one-term E4M3 projection takes the tied method's E4M3 codes and scales")
        x = x.resolve_neg().contiguous()
        if a_scale is not None:
            a_scale = a_scale.resolve_neg().contiguous()
        planes = ([r.words], [r.table16], [r.init], [r.has_init], [r.wscale], [r.runs], [r.bdesc],
                  [r.rows], [r.tile_words], [r.slot_words], r.cols)
        if self.two_term:
            return _fused_window_dense_t2(x, *planes)
        return _fused_window_dense(x, a_scale, *planes, r.fp8)


class E2M1Vocabulary:
    """One shard of a tied E2M1 vocabulary on CUDA: one dense E2M1 role and the wire's weight global.

    ``apply`` is ``tessera::fused_window_dense_e2m1``; ``gather`` reads the same planes and scales
    each value by the weight global, which the role keeps only as a ratio to the activation global.
    """

    def __init__(self, role, weight_global):
        self.role, self.weight_global = role, weight_global

    @property
    def device(self):
        return self.role.words.device

    @property
    def gather_pair(self):
        return cuda_tied_pairs("e2m1")[0]

    @property
    def launch_pair(self):
        return cuda_tied_pairs("e2m1")[1]

    def named_tensors(self):
        yield from (*self.role.named_tensors(), ("weight_global", self.weight_global))

    def packed_bytes(self):
        return sum(t.numel() * t.element_size() for _, t in self.named_tensors())

    def gather(self, ids):
        r = self.role
        return _fused_gather_e2m1(ids, r.words, r.codes, r.init, r.has_init, r.plane, r.lut, self.weight_global,
                                  r.runs, r.desc, r.rows, r.tile_words)

    def apply(self, x):
        from .nvfp4_route import _dense

        r = self.role
        if x.ndim != 2 or int(x.shape[1]) != r.cols or x.dtype != torch.bfloat16 or x.device != self.device:
            raise ValueError(f"{VOCAB_OWNER} E2M1 projection expects BF16 [M, {r.cols}] on {self.device}, "
                             f"got {x.dtype} {tuple(x.shape)} on {x.device}")
        x = x.resolve_neg().contiguous()
        return _dense(x, r.gs, [r.rows], [r.tile_words], [r.slot_words], [r.words], [r.codes], [r.init],
                      [r.has_init], [r.plane], [r.lut], [r.ratio], [r.runs], [r.desc])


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


def _require_gather_entry(lib, entry, library):
    """Refuse at load a cached library binary built before its gather entry existed."""
    if not hasattr(lib, entry):
        raise ValueError(f"{VOCAB_OWNER}: the loaded {library!r} fused window library has no {entry}; "
                         "rebuild it from this source (a TESSERA_LOAD_BUILT binary predates tessera#2434)")


def prepare_tied_vocab(blob, scheme, cut, device, scale, *, shared_tables=None):
    on_rdna = rdna_target.is_rdna_device(device)
    priced = scheme.get("native_library")
    if on_rdna == (priced is not None):
        raise ValueError(f"{VOCAB_OWNER}: tied_vocab is priced for {'CUDA' if priced else 'RDNA'}, "
                         f"but the device is {'RDNA' if on_rdna else 'not RDNA'}; re-export for this platform")
    if on_rdna:
        rdna_target.require_rdna_device(device, VOCAB_OWNER)
    from .backend import probed_platform_token

    (name, wire), = parse_compact_blob_for_scheme(
        blob, scheme, VOCAB_OWNER, device=device, shared_tables=shared_tables,
        platform=probed_platform_token(device) if scheme.get("plane") == "MX" else None)
    meta = wire.metadata
    require_no_post_decode_transforms(release_positions=meta.release_positions,
                                      diagonals=meta.has_diagonals, rotation=meta.rotation)
    if requires_input_global_scale(scheme["activation_contract"]):
        # Whole tiles on CUDA too: the gather reads whole tiles.
        unit = prepare_window_lut_compact(wire, rows=cut, device=device)
        if not on_rdna:
            from ..routed_fused_e2m1 import prepare_dense_role
            from .native_ops import require_native_fp4_quant

            if priced != "e2m1":
                raise ValueError(f"{VOCAB_OWNER}: E2M1 tied_vocab needs native_library 'e2m1', got {priced!r}")
            require_native_fp4_quant(f"{VOCAB_OWNER}: the tied vocabulary's A side")
            weight = torch.tensor([unit.global_scale], dtype=torch.float32, device=device)
            owner = E2M1Vocabulary(prepare_dense_role(unit, scale), weight)
            _require_gather_entry(_gather_ext(device, "e2m1"), "dense_gather_fp4", "e2m1")
            return owner
        from .rdna_a4_dispatch import prepare_rdna_a4_dense
        return prepare_rdna_a4_dense([(name, unit)], device=device, input_global=scale, context=VOCAB_OWNER)
    two_term = scheme["activation_contract"] == FP8_T2
    if not on_rdna:
        from .. import routed_fused as rf
        from ..window_gemm import prepare_window_gemm

        family = "value" if scheme["family"] == "TESSERA_BF16" else "e4m3"
        rf.library_for_device(family, device, native_library=priced, target=VOCAB_OWNER)
        unit = prepare_window_compact(wire, rows=cut, device=device, family=family)
        # One-term E4M3 takes the tied method's own codes and scales (_unfloored_fp8), not vLLM's quantizer.
        role = rf.prepare_dense_role(prepare_window_gemm(unit, quantizer=None), two_term=two_term,
                                     prequantized=not two_term, native_library=priced, target=VOCAB_OWNER)
        _require_gather_entry(_gather_ext(device, role.library),
                              "dense_gather" if role.mx_scale is None else "dense_gather_mx", role.library)
        return FusedVocabulary(role, two_term=two_term)
    from .rdna_window_dispatch import prepare_rdna_window_dense
    unit = prepare_window_compact(wire, rows=cut, device=device)
    return prepare_rdna_window_dense([(name, unit)], device=device, family=unit.family,
                                     two_term=two_term, context=VOCAB_OWNER)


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
                                                partition(layer), wire.device, None if scale is None else scale.item(),
                                                shared_tables=checkpoint_shared_tables())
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
                cuda = isinstance(prepared, (FusedVocabulary, E2M1Vocabulary))
                pair = prepared.gather_pair if cuda else gather_pair(scheme["grid"])
                self.record(layer, prepared, "tied_vocab_gather", pair)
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
