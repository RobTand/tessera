"""Discrete-GPU UVA mapped pinned-host input embedding gather, declared or automatic.

On verified discrete GPUs (``is_integrated == 0`` and mapped pinned-host
registration verified on CUDA or ROCm), an untied passthrough BF16 input
``VocabParallelEmbedding`` is staged into page-aligned pinned host memory and
mapped into the GPU's virtual address space via DLPack over the UVA device
pointer. Decode gathers read only the requested 1-2 rows over PCIe at 0.000 KL,
zero VRAM for the embedding table, zero host synchronizations, and full
CUDA-graph capture/replay safety.

On unified-memory devices (DGX Spark GB10, AMD Strix Halo, Apple Silicon MPS)
or any unverified topology, the automatic rule leaves the stock VRAM-resident
embedding untouched. Checkpoints declaring Tessera ``embedding_gather``
(``EmbeddingShard``) always take precedence on every hardware topology.

A checkpoint can declare the placement instead (``quantization_config.embed_placement``,
read through ``TesseraConfig.embed_placement_for``) under any module prefix.
``host_pinned`` binds the module on every topology, so a UMA device, a tied or
added vocabulary, an output head or an MTP draft refuses at load and never falls
back to VRAM. ``device`` keeps the stock embedding. An unnamed constructor
whose geometry is the text vocabulary takes the one declared placement.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import mmap
from typing import Any

import torch
import torch.nn.functional as F

from .host_topology import (
    DL_DEVICE_CPU as _DL_DEVICE_CPU,
    DL_DEVICE_CUDA as _DL_DEVICE_CUDA,
    DL_DEVICE_ROCM as _DL_DEVICE_ROCM,
    HOST_REGISTER_PORTABLE_MAPPED,
    HostMemoryTopology,
    _LIVE_DL_CAPSULES,
    detect_host_topology,
    dlpack_tensor_from_ptr,
    require_discrete_mapped_host,
    resolve_mapped_device_pointer,
)

__all__ = [
    "ANONYMOUS_EMBEDDING_PREFIX",
    "PINNED_EMBEDDING_DECODER",
    "PINNED_EMBEDDING_KIND",
    "PartitionedHostGather",
    "PinnedHostEmbedding",
    "build_pinned_embedding_method",
    "install",
    "should_use_pinned_embedding",
    "vocab_shard",
]

PINNED_EMBEDDING_KIND = "pinned_host_embedding"
PINNED_EMBEDDING_DECODER = "pinned_host_uva_gather"
ANONYMOUS_EMBEDDING_PREFIX = "embed_tokens"

_STRUCTURE_EMBEDDING = "embedding_gather"
_MTP_DRAFT_ARCHITECTURES = frozenset(("Glm5NextMTPModel", "Qwen4ExpMTP"))
_EMBEDDING_OWNERS = frozenset((
    "model.embed_tokens",
    "language_model.model.embed_tokens",
    "model.language_model.embed_tokens",
    ANONYMOUS_EMBEDDING_PREFIX,
))

_DLPACK_DTYPES = frozenset((torch.bfloat16, torch.float16, torch.float32))


def _dlpack_tensor_from_ptr(
    data_ptr: int,
    shape: tuple[int, int],
    dtype: torch.dtype,
    *,
    device_type: int,
    device_id: int,
    owner: Any,
) -> torch.Tensor:
    return dlpack_tensor_from_ptr(
        data_ptr, shape, dtype, device_type=device_type, device_id=device_id,
        owner=owner, torch_module=torch,
    )


def _resolve_target_device(device: Any) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        if not torch.cuda.is_available():
            raise RuntimeError("pinned-host embedding requires an active CUDA/ROCm device")
        return torch.device("cuda", int(torch.cuda.current_device()))
    return dev


class _PinnedHostAllocation:
    """Dedicated page-aligned anonymous mmap buffer optionally registered for GPU UVA reads."""

    def __init__(self, rows: int, cols: int, dtype: torch.dtype):
        self.rows = int(rows)
        self.cols = int(cols)
        self.dtype = dtype
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        self.nbytes = self.rows * self.cols * elem_bytes
        page = mmap.PAGESIZE
        self.aligned_nbytes = max(page, ((self.nbytes + page - 1) // page) * page)
        self._mm: mmap.mmap | None = mmap.mmap(-1, self.aligned_nbytes)
        self.host_weight: torch.Tensor | None = torch.frombuffer(
            self._mm, dtype=dtype, count=self.rows * self.cols,
        ).reshape(self.rows, self.cols)
        self.host_ptr = int(self.host_weight.data_ptr())
        self.device_ptr: int | None = None
        self._unregister: Any = None

    def register_mapped(self, backend: str, cudart: Any) -> int:
        if cudart is None or not hasattr(cudart, "cudaHostRegister"):
            raise RuntimeError("torch.cuda.cudart().cudaHostRegister is unavailable")
        rc = int(cudart.cudaHostRegister(self.host_ptr, self.aligned_nbytes, HOST_REGISTER_PORTABLE_MAPPED))
        if rc != 0:
            raise RuntimeError(f"cudaHostRegister(Portable|Mapped) failed with error {rc}")
        unregister = getattr(cudart, "cudaHostUnregister", None)
        ptr = self.host_ptr
        self._unregister = (lambda: unregister(ptr)) if unregister is not None else None
        try:
            self.device_ptr = resolve_mapped_device_pointer(self.host_ptr, backend)
        except Exception:
            self.unregister()
            raise
        return self.device_ptr

    def unregister(self) -> None:
        fn, self._unregister = self._unregister, None
        if fn is not None:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        self.unregister()
        self.host_weight = None
        mm, self._mm = self._mm, None
        if mm is not None:
            try:
                mm.close()
            except Exception:  # noqa: BLE001
                pass

    def __del__(self) -> None:
        self.close()


def _map_allocation_for_device(
    alloc: _PinnedHostAllocation,
    target_device: torch.device,
    topo: HostMemoryTopology,
) -> torch.Tensor:
    resolved = _resolve_target_device(target_device)
    if resolved.type == "cuda":
        dev_ptr = alloc.register_mapped(topo.backend, torch.cuda.cudart())
        dl_dev = _DL_DEVICE_ROCM if topo.backend == "hip" else _DL_DEVICE_CUDA
        return _dlpack_tensor_from_ptr(
            dev_ptr, (alloc.rows, alloc.cols), alloc.dtype,
            device_type=dl_dev, device_id=int(resolved.index), owner=alloc,
        )
    if resolved.type == "cpu":
        return _dlpack_tensor_from_ptr(
            alloc.host_ptr, (alloc.rows, alloc.cols), alloc.dtype,
            device_type=_DL_DEVICE_CPU, device_id=0, owner=alloc,
        )
    raise RuntimeError(f"pinned-host embedding cannot map host memory for device {resolved}")


def _require_token_ids(ids: torch.Tensor, rows: int) -> None:
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"embedding token IDs require int32 or int64, got {ids.dtype}")
    torch._assert_async(((ids >= 0) & (ids < rows)).all(), "embedding token ID outside vocabulary")


def _check_global_ids(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
    ids = args[0] if args else kwargs["input_"]
    _require_token_ids(ids, module.org_vocab_size)
    if ids.is_neg():
        resolved = ids.resolve_neg()
        if args:
            return (resolved, *args[1:]), kwargs
        return args, dict(kwargs, input_=resolved)
    return None


class PinnedHostEmbedding(torch.nn.Module):
    """Zero-VRAM mapped pinned-host embedding table with CUDA-graph-safe gather."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        target_device: torch.device,
        topology: HostMemoryTopology,
    ):
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"pinned-host embedding expects a 2-D table, got shape {tuple(weight.shape)}")
        self.rows, self.columns = int(weight.shape[0]), int(weight.shape[1])
        self.dtype = weight.dtype
        self.target_device = _resolve_target_device(target_device)
        self.topology = topology
        self._allocation: _PinnedHostAllocation | None = None
        self._gather_weight: torch.Tensor | None = None
        if self.rows == 0:
            return

        alloc = _PinnedHostAllocation(self.rows, self.columns, self.dtype)
        mapped = None
        ctx = (
            torch.cuda.device(self.target_device)
            if self.target_device.type == "cuda" and torch.cuda.is_available() and hasattr(torch.cuda, "device")
            else contextlib.nullcontext()
        )
        try:
            alloc.host_weight.copy_(weight.detach().to("cpu", non_blocking=False))
            with ctx:
                mapped = _map_allocation_for_device(alloc, self.target_device, topology)
                probe_id = torch.zeros((1,), dtype=torch.int64, device=self.target_device)
                observed = F.embedding(probe_id, mapped).to("cpu")
            if not torch.equal(observed, alloc.host_weight[:1]):
                raise RuntimeError(
                    "pinned-host embedding load self-check failed: mapped device read differs from host table"
                )
        except Exception:
            del mapped
            alloc.close()
            raise
        self._allocation = alloc
        self._gather_weight = mapped

    @property
    def host_weight(self) -> torch.Tensor | None:
        return None if self._allocation is None else self._allocation.host_weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.rows == 0:
            return ids.new_zeros((*ids.shape, self.columns), dtype=self.dtype)
        _require_token_ids(ids, self.rows)
        return F.embedding(ids.resolve_neg(), self._gather_weight)


#: ``vllm.model_executor.layers.vocab_parallel_embedding.DEFAULT_VOCAB_PADDING_SIZE``.
VOCAB_PADDING = 64


def vocab_shard(org_vocab_size: int, tp_rank: int, tp_size: int, pad_to: int = VOCAB_PADDING) -> tuple[int, int]:
    """Rank ``tp_rank``'s ``[start, stop)`` rows, as ``VocabParallelEmbedding`` shards an unpadded vocabulary."""
    padded = -(-org_vocab_size // pad_to) * pad_to
    if not 0 <= tp_rank < tp_size or padded % tp_size:
        raise ValueError(f"vocabulary of {org_vocab_size} rows padded to {padded} cannot shard "
                         f"for rank {tp_rank} of {tp_size}")
    start = tp_rank * (padded // tp_size)
    return min(start, org_vocab_size), min(start + padded // tp_size, org_vocab_size)


class PartitionedHostGather(torch.nn.Module):
    """One TP rank's rows of a host gather table (input embedding, PLE or Engram), on a discrete GPU only.

    ``forward`` checks every global ID against the whole vocabulary on every
    rank, empty ranks included, and then masks them as ``VocabParallelEmbedding``
    does: an ID outside this rank's rows reads local row 0, and its output row
    is then filled with zeros. The sum over ranks is the full gather.
    """

    def __init__(self, weight: torch.Tensor, *, tp_rank: int, tp_size: int, target_device: Any,
                 topology: HostMemoryTopology, pad_to: int = VOCAB_PADDING):
        super().__init__()
        require_discrete_mapped_host(topology, "PartitionedHostGather")
        self.org_vocab_size = int(weight.shape[0])
        self.start, self.stop = vocab_shard(self.org_vocab_size, tp_rank, tp_size, pad_to)
        self.table = PinnedHostEmbedding(weight[self.start:self.stop], target_device=target_device,
                                         topology=topology)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        _require_token_ids(ids, self.org_vocab_size)
        ids = ids.resolve_neg()
        inside = (ids >= self.start) & (ids < self.stop)
        return self.table(inside * (ids - self.start)).masked_fill_(~inside.unsqueeze(-1), 0)


def _is_mtp_draft_model_config(vllm_config: Any) -> bool:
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


def _explicitly_untied(vllm_config: Any) -> bool:
    model = getattr(vllm_config, "model_config", None)
    scopes = (getattr(model, "hf_config", None), getattr(model, "hf_text_config", None))
    ties = [getattr(cfg, "tie_word_embeddings") for cfg in scopes if hasattr(cfg, "tie_word_embeddings")]
    return bool(ties) and all(value is False for value in ties)


def _has_declared_embedding_shard(quant: Any) -> bool:
    target_scheme = getattr(quant, "target_scheme", None)
    if not isinstance(target_scheme, dict):
        return False
    return any(
        isinstance(scheme, dict) and scheme.get("structure") == _STRUCTURE_EMBEDDING
        for scheme in target_scheme.values()
    )


def _configured_device(vllm_config: Any) -> Any:
    dev = getattr(getattr(vllm_config, "device_config", None), "device", None)
    if dev is not None:
        return dev
    default_fn = getattr(torch, "get_default_device", None)
    if callable(default_fn):
        default_dev = default_fn()
        if default_dev.type == "cuda":
            return default_dev
    return None


def _expected_vocab_geometry(vllm_config: Any) -> tuple[int, int] | None:
    model = getattr(vllm_config, "model_config", None)
    for cfg in (getattr(model, "hf_text_config", None), getattr(model, "hf_config", None)):
        vocab = getattr(cfg, "vocab_size", None)
        hidden = getattr(cfg, "hidden_size", None)
        if type(vocab) is int and type(hidden) is int and vocab > 0 and hidden > 0:
            return vocab, hidden
    return None


def should_use_pinned_embedding(quant: Any, layer: Any, prefix: str) -> bool:
    """Whether ``TesseraConfig.get_quant_method`` should serve ``layer`` via pinned-host gather."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    placement = quant.embed_placement_for(prefix)
    if placement is not None:
        return placement == "host_pinned"
    if not isinstance(layer, VocabParallelEmbedding) or isinstance(layer, ParallelLMHead):
        return False
    if getattr(layer, "org_vocab_size", None) != getattr(layer, "num_embeddings", None):
        return False
    if getattr(quant, "_tied_scheme", None):
        return False
    if _has_declared_embedding_shard(quant):
        return False
    if prefix not in _EMBEDDING_OWNERS:
        return False
    lookup, targets, _ignored = quant._module_lookup(prefix)
    if isinstance(targets, dict) and lookup in targets:
        return False
    current = get_current_vllm_config_or_none()
    if current is None or _is_mtp_draft_model_config(current) or not _explicitly_untied(current):
        return False
    return detect_host_topology(_configured_device(current)).discrete_mapped_host


def build_pinned_embedding_method(
    prefix: str,
    layer: Any,
    *,
    target_device: Any = None,
    declared: bool = False,
):
    """Build a ``QuantizeMethodBase`` serving ``layer`` from mapped pinned host memory.

    A ``declared`` table was priced as BF16 at export, so it stages and loads BF16 only:
    any other ``params_dtype`` or checkpoint dtype would change the bytes it holds.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    from .telemetry import emit_route

    current = get_current_vllm_config_or_none()
    if not isinstance(layer, VocabParallelEmbedding) or isinstance(layer, ParallelLMHead):
        raise ValueError(f"{prefix}: pinned_host_embedding serves only an input VocabParallelEmbedding, "
                         f"not {type(layer).__name__}")
    if _is_mtp_draft_model_config(current):
        raise ValueError(f"{prefix}: pinned_host_embedding does not serve an MTP draft's own vocabulary")
    if not _explicitly_untied(current):
        raise ValueError(f"{prefix}: pinned_host_embedding requires an explicitly untied vocabulary")
    if int(layer.org_vocab_size) != int(layer.num_embeddings):
        raise ValueError(
            f"{prefix}: pinned_host_embedding does not support added or LoRA vocabulary "
            f"(org_vocab_size={layer.org_vocab_size}, num_embeddings={layer.num_embeddings})"
        )
    resolved_device = _resolve_target_device(
        target_device if target_device is not None else (_configured_device(current) or "cpu")
    )
    topo = detect_host_topology(resolved_device)
    require_discrete_mapped_host(topo, f"{prefix}: pinned_host_embedding")
    indices = layer.shard_indices
    start = int(indices.org_vocab_start_index)
    stop = int(indices.org_vocab_end_index)
    local_rows = max(0, stop - start)
    cols = int(layer.embedding_dim)
    layer.prefix = prefix

    class PinnedHostEmbeddingMethod(QuantizeMethodBase):
        #: Tell vLLM >= v0.30 ``device_loading_context`` to leave staged CPU
        #: weights on host before ``process_weights_after_loading`` (0 B load peak).
        requires_device_loading = False

        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            weight_loader,
            **kwargs,
        ):
            if (
                input_size_per_partition != input_size
                or input_size != cols
                or len(output_partition_sizes) != 1
                or output_partition_sizes[0] != layer.num_embeddings_per_partition
                or output_size != layer.num_embeddings_padded
            ):
                raise ValueError(f"{prefix}: incompatible vocabulary partition geometry")
            if params_dtype not in ((torch.bfloat16,) if declared else _DLPACK_DTYPES):
                raise ValueError(f"{prefix}: unsupported pinned-host embedding dtype {params_dtype}"
                                 + (" (a declared host_pinned table is BF16)" if declared else ""))
            self.dtype = params_dtype
            # Stage on CPU during weight loading so load-time peak VRAM stays 0 B.
            weight = torch.nn.Parameter(
                torch.zeros((output_partition_sizes[0], input_size_per_partition),
                            dtype=params_dtype, device="cpu"),
                requires_grad=False,
            )
            def load_bf16(param, loaded_weight, *args, **kwargs):
                if loaded_weight.dtype != torch.bfloat16:
                    raise ValueError(f"{prefix}: a declared host_pinned table loads BF16, got {loaded_weight.dtype}")
                return weight_loader(param, loaded_weight, *args, **kwargs)

            weight.weight_loader = load_bf16 if declared else weight_loader
            weight.output_dim = 0
            weight.input_dim = 1
            for attr_name, attr_val in (kwargs.get("extra_weight_attrs") or {}).items():
                setattr(weight, attr_name, attr_val)
            layer.register_parameter("weight", weight)
            layer.register_forward_pre_hook(_check_global_ids, with_kwargs=True)

        def process_weights_after_loading(self, layer):
            staged = layer.weight.detach()[:local_rows]
            layer.pinned_gather = PinnedHostEmbedding(
                staged, target_device=resolved_device, topology=topo,
            )
            del staged
            del layer.weight

        def resident_tensors(self, layer):
            return ()

        def pinned_host_tensors(self, layer):
            pg = getattr(layer, "pinned_gather", None)
            if pg is None or pg.host_weight is None:
                return ()
            return (("weight", pg.host_weight),)

        def embedding(self, layer, input_):
            output = layer.pinned_gather(input_)
            emit_route(
                layer,
                kind=PINNED_EMBEDDING_KIND,
                policy=f"{str(self.dtype).removeprefix('torch.')}:pinned_host",
                symbol="PinnedHostEmbedding.forward",
                decoder=PINNED_EMBEDDING_DECODER,
            )
            return output

        def apply(self, layer, x, bias=None):
            raise ValueError(f"{prefix}: pinned_host_embedding cannot project a tied output head")

    return PinnedHostEmbeddingMethod()


def _selected_pinned_target(
    prefix: str,
    num_embeddings: Any,
    embedding_dim: Any,
    org_num_embeddings: Any,
    config_type: type,
    given: Any = None,
):
    """The ``(quant_config, prefix)`` a constructor takes, or ``(None, None)`` to leave it as called.

    ``given`` is a Tessera config the constructor already passes with no prefix: it takes
    only the one declared owner, so its own ``get_quant_method`` serves the placement.
    """
    from vllm.config import get_current_vllm_config_or_none

    current = get_current_vllm_config_or_none()
    quant = getattr(current, "quant_config", None) if given is None else given
    if (not isinstance(quant, config_type) or _is_mtp_draft_model_config(current)
            or given is not None and current is not None and getattr(current, "quant_config", None) is not given):
        return None, None
    claimed = getattr(quant, "_tessera_claimed_pinned_embeddings", None)
    if claimed is None:
        claimed = set()
        setattr(quant, "_tessera_claimed_pinned_embeddings", claimed)
    rows = num_embeddings if org_num_embeddings is None else org_num_embeddings
    declared = list(quant.embed_placement)
    geometry = _expected_vocab_geometry(current)
    if (not prefix and len(declared) == 1 and declared[0] not in claimed
            and ((rows, embedding_dim) == geometry or geometry is None and given is not None)):
        prefix = declared[0]
    placement = quant.embed_placement_for(prefix) if prefix else None
    if placement is not None:
        # A declared host_pinned module binds on every topology, so its builder refuses
        # what it cannot serve; a declared device module keeps the stock embedding.
        claimed.add(prefix)
        return (quant, prefix) if placement == "host_pinned" or given is not None else (None, None)
    if given is not None:
        return None, None
    if getattr(quant, "_tied_scheme", None):
        return None, None
    if _has_declared_embedding_shard(quant):
        return None, None
    if not _explicitly_untied(current):
        return None, None
    if org_num_embeddings is not None and org_num_embeddings != num_embeddings:
        return None, None
    if not detect_host_topology(_configured_device(current)).discrete_mapped_host:
        return None, None

    if prefix:
        if prefix not in _EMBEDDING_OWNERS:
            return None, None
        lookup, targets, _ignored = quant._module_lookup(prefix)
        if isinstance(targets, dict) and lookup in targets:
            return None, None
        claimed.add(prefix)
        return quant, prefix

    if geometry is None or (rows, embedding_dim) != geometry:
        return None, None
    if ANONYMOUS_EMBEDDING_PREFIX in claimed:
        return None, None
    claimed.add(ANONYMOUS_EMBEDDING_PREFIX)
    return quant, ANONYMOUS_EMBEDDING_PREFIX


def install(config_type: type) -> None:
    """Wire a declared host_pinned or automatic untied passthrough VocabParallelEmbedding."""
    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )
    except ImportError:
        return
    original = VocabParallelEmbedding.__init__
    if getattr(original, "_tessera_pinned_embedding_routes", False):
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
                quant, resolved_prefix = _selected_pinned_target(
                    bound.arguments.get("prefix", ""),
                    bound.arguments.get("num_embeddings"),
                    bound.arguments.get("embedding_dim"),
                    bound.arguments.get("org_num_embeddings"),
                    config_type,
                    given,
                )
                if quant is not None:
                    bound.arguments["quant_config"] = quant
                    bound.arguments["prefix"] = resolved_prefix
            return original(*bound.args, **bound.kwargs)
        return original(self, *args, **kwargs)

    construct._tessera_pinned_embedding_routes = True
    VocabParallelEmbedding.__init__ = construct
