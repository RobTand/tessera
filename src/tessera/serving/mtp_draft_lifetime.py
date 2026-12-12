"""Avoid vocabulary storage that stock GLM and Qwen4 MTP loading discards or duplicates.

The target must NOT be exposed to draft loading or post-processing. Parameter-
free placeholders survive only until stock unconditional MTP target sharing.
Context-local constructor dispatch leaves unrelated threads/loads unchanged.

Only inspected vLLM interfaces are supported, each identified by the source
digests of every module the patch touches (``_INTERFACES``). A serve whose
sources match none of them declines: it loads the stock way and logs that the
saving is absent (tessera#749). A recognized interface that misbehaves (a
changed signature, an unsupported target layout, sharing that leaves a
placeholder behind) still fails closed.

QWEN4 (tessera#2747, vLLM ``dae9b505a``). ``Qwen4ExpMTP`` builds an unquantized
``lm_head`` and ``embed_tokens``, fills them from the target's tensors, and stock
``load_eagle_model`` replaces both with the target's modules (PP=1, no ``has_own_*``
flag, no weight read). So the load fills two vocabulary copies (2 x 1.02 GB BF16)
only to drop them, and a Tessera head's or embedding's wire tensors reach modules
with no parameter for them. Both become placeholders whose tensors the draft load
skips; this module verifies that stock installed the target's modules. It binds
nothing and reads no weight, so any target vocabulary owner works.
"""
from __future__ import annotations

# vLLM is optional and absent from the device-less development interpreter.
# pyright: reportMissingImports=false

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property, wraps
import hashlib
import importlib
import inspect
import logging
from pathlib import Path
from threading import RLock
from typing import Any

import torch

from ..metadata import glm_mtp_vocab_weights

_log = logging.getLogger(__name__)

# The modules the patch reads or rebinds, after the GLM MTP module, in the
# digest order of ``_Interface.digests``.
_COMMON_MODULES = (
    "vllm.model_executor.models.deepseek_mtp",
    "vllm.v1.spec_decode.llm_base_proposer",
    "vllm.v1.worker.gpu.spec_decode.mtp.speculator",
    "vllm.v1.worker.gpu.spec_decode.eagle.utils",
    "vllm.model_executor.layers.vocab_parallel_embedding",
    "vllm.model_executor.model_loader.base_loader",
    "vllm.model_executor.model_loader.utils",
)


@dataclass(frozen=True)
class _Interface:
    """One inspected construction/load/share interface.

    ``draft_heads``: stock draft construction builds a per-layer
    ``shared_head.head`` ParallelLMHead that target sharing then discards. The
    nightly builds ``SharedHead(defer_lm_head=True)`` (no head storage), so only
    the draft ``embed_tokens`` is left to intercept there.

    ``draft_load_rename``: the checkpoint-prefix rule the draft class applies
    inside ``load_weights`` without declaring an ``hf_to_vllm_mapper``, so vLLM
    never hands it to the quant config (``TesseraConfig._module_lookup`` adopts
    it). None where the class declares its mapper (fd4a15126's image carries
    ``Glm5NextMTP.hf_to_vllm_mapper``).
    """
    name: str
    glm_module: str
    digests: tuple[str, ...]  # the GLM MTP module, then _COMMON_MODULES
    draft_heads: bool
    draft_load_rename: tuple[str, str] | None = None


_INTERFACES = (
    # Source copies inspected for tessera#645: the GLM image's
    # mtp-census/vllm-src, and fd4a15126's V2 mtp/speculator.py and
    # eagle/utils.py.
    _Interface(
        "fd4a15126", "vllm.models.glm5next.nvidia.mtp",
        ("45124573a928ecd76e6bd4f595aec3c3d98d81a71fc7a41fb32564ace560b7d1",
         "e9270724c39a0152dc0a66b94622ebddd384c592534cbbf38d2f43c0ba1592d0",
         "86fdf5cc84b35ff568ba8d0ab067ce827c1b32f3c5f5e49b9bcdd8f89accfb81",
         "1fcffbf5e5a85e4c901bd71c65a73da814e7273627276dbdfebf367720a0bc1a",
         "65d882b8fb476eb0dd6161247346cd7b0392b22832abf36fbb11e795979f9e28",
         "a187d541a61455d6967b98ff3b9837a752e4f5bd5ab9c91de4aeca881f612c3a",
         "f17471235e9e349dee6a2b3a795979187c51cc69f26d238e47d8e37c0766b8d4",
         "6cd928c158703de94223b056d25fb58b38db49befb2f3c7aee1b5e97daca1e86"),
        draft_heads=True),
    # tessera#749: sha256 of each module inside
    # localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705... (U4_STACK
    # nightly-20260929, vLLM 0.30.1rc1.dev336+gaf5b4857e).
    _Interface(
        "nightly-20260929", "vllm.models.glm5next.common.mtp",
        ("b0a8f47402cd61d8459339f79e5a52448927eae52bc2d9602fea3c0469c085b3",
         "aae80e30b2dbfd1df41b83f51aaba4722e9f2dc3b4479d2a38ce1e32926fac11",
         "5793b956de30b63ff56a81b730af30bab6ebb6cf45914b2638ed58d67c9bceff",
         "926d6c9ffdb368c971647911a60493820d056ce236fcae9d94a42fa2e006255d",
         "a6d4830323e4c134b78d580e57036decee382c08e59ba17a2c5383e7af1f1802",
         "01576027a0262d2135800aab0ddb2fe2701fae2177c33f8ad2426240b6e04073",
         "5291c330c4ed5634a9ea1d535364c26162b60251aa2af03fd409b88c34d836e2",
         "e6e3477d926deb12fd1b50d4e6a7d649f97a5c2b6524cc2e4a604c80bb653f20"),
        draft_heads=False,
        # common/mtp.py load_weights: ``if name.startswith("model.language_model."):
        # name = name.replace("model.language_model.", "model.", 1)``; the class
        # declares no hf_to_vllm_mapper.
        draft_load_rename=("model.language_model.", "model.")),
)


@dataclass
class _DraftLoad:
    embedding: Any
    head: Any
    vocab_size: int
    hidden_size: int
    first_layer: int
    layer_count: int
    quant_config: Any
    draft_heads: bool = True
    constructed: list[str] = field(default_factory=list)

    @property
    def heads(self) -> set[str]:
        return {f"model.layers.{i}.head" for i in
                range(self.first_layer, self.first_layer + self.layer_count)}

    @property
    def intercepted(self) -> set[str]:
        return {"model.embed_tokens"} | (self.heads if self.draft_heads else set())

    def expected(self, head: bool) -> set[str]:
        """The construction prefixes this load turns into placeholders."""
        return self.heads if head else {"model.embed_tokens"}

    def accepts(self, values: dict, head: bool) -> bool:
        """Whether an intercepted construction is the one the interface builds."""
        return (values.get("num_embeddings") == self.vocab_size
                and values.get("embedding_dim") == self.hidden_size
                and (not head or values.get("quant_config") is self.quant_config))

    @cached_property
    def shared_weights(self) -> set[str]:
        return (glm_mtp_vocab_weights(self.first_layer, self.layer_count, head=False)
                | glm_mtp_vocab_weights(self.first_layer, self.layer_count, head=True))


#: tessera#2747: the modules the Qwen4ExpMTP patch reads, rebinds or relies on. sha256 of
#: each at vLLM ``dae9b505a`` (cell image ``8bcb1465…``); the draft module matched the
#: image's own copy (Smoke 2 ``srcdump2``).
_QWEN4_MODULES = (
    "vllm.models.qwen4_exp.nvidia.mtp",
    "vllm.v1.worker.gpu.spec_decode.mtp.speculator",
    "vllm.v1.worker.gpu.spec_decode.eagle.utils",
    "vllm.model_executor.layers.vocab_parallel_embedding",
    "vllm.models.qwen4_exp.nvidia.low_latency_gemm",
    "vllm.model_executor.model_loader.base_loader",
    "vllm.model_executor.model_loader.utils",
)
_QWEN4_DIGESTS = (
    "5de0c296fc30d7cd7bad6440d6d5b4b7e1801dcd3d3b474d8f40e64f757d2eb3",
    "f622a9b19e787065cb16ca91e375c0f7f8187721f33dd0ecf58cd20657f7737c",
    "524af010b515daeb11c522bccebee0b376be9c800efa814ac41bd5b121c24968",
    "0501f71ac962c44bfb20bd1eb6b631e1321dfa53f4f5b2c10bd6dbab3af55545",
    "ef7891fed11635f8372b2af451da2a02c56ef0118cf9949a76041acb4a667c5c",
    "3139ad5e6e5b0acdc0e0e789fe9a6198af7832d6f165cba6a160fc62f630e394",
    "3e468a60683e12b1cd19242358d8fe555ed97ffe8ccf2bf14480b18d6de66f5d",
)
_QWEN4_DRAFT_ARCHITECTURE = "Qwen4ExpMTP"


@dataclass
class _Qwen4DraftLoad:
    """One Qwen4ExpMTP draft load and the target vocabulary modules it shares."""
    embedding: Any
    head: Any
    vocab_size: int
    hidden_size: int
    remap: Any  # the draft module's own checkpoint-name rule
    constructed: list[str] = field(default_factory=list)

    def expected(self, head: bool) -> set[str]:
        # Qwen4ExpMTP: ``ParallelLMHead(..., prefix="lm_head")`` and a prefix-less
        # ``VocabParallelEmbedding`` in its predictor.
        return {"lm_head"} if head else {""}

    def accepts(self, values: dict, head: bool) -> bool:
        return (values.get("num_embeddings") == self.vocab_size
                and values.get("embedding_dim") == self.hidden_size
                and values.get("quant_config") is None)

    def shared(self, name: str) -> bool:
        """Whether a checkpoint tensor belongs to a vocabulary the target already holds."""
        mapped = self.remap(name)
        if mapped is None:
            return False
        if mapped.startswith("model.embed_tokens."):
            # The draft strips a wrapping language-model prefix before its own rules, so a
            # dedicated tensor may arrive as model.language_model.mtp.embed_tokens.*.
            bare = next((name.removeprefix(wrap) for wrap in ("model.language_model.",
                                                               "language_model.")
                         if name.startswith(wrap)), name)
            if bare.startswith(("mtp.", "model.mtp.")):
                raise RuntimeError(
                    f"Tessera Qwen4 MTP: the checkpoint carries a dedicated draft embedding "
                    f"{name!r} although mtp_use_dedicated_embeddings is False")
            return True
        return mapped.startswith("lm_head.")


_LOAD: ContextVar[_DraftLoad | _Qwen4DraftLoad | None] = ContextVar(
    "tessera_mtp_draft_load", default=None)
_INSTALL_LOCK = RLock()


class _UnallocatedVocabulary(torch.nn.Module):
    """No parameter, quant method or forward; stock sharing must remove it."""


def require_source_digest(module: Any, expected: str, purpose: str =
                          "vocabulary allocation avoidance requires the inspected "
                          "construction/load/share interface") -> None:
    path = getattr(module, "__file__", None)
    try:
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    except OSError as exc:
        raise RuntimeError(f"Tessera MTP source identity unreadable: {path}") from exc
    if actual != expected:
        raise RuntimeError(
            f"Tessera MTP unsupported source identity for {module.__name__}: "
            f"expected {expected}, got {actual}; {purpose}")


def _require_supported_sources(interface: _Interface, *modules: Any) -> None:
    for module, digest in zip(modules, interface.digests, strict=True):
        require_source_digest(module, digest)


_IMPORT_ERRORS: dict[str, str] = {}


def _import(name: str) -> Any:
    """The module, or None when it is absent or fails to import.

    A candidate interface's module failing at import is a non-match, never a
    reason to fail a serve the stock loader would run.
    """
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - any import failure is a non-match
        _IMPORT_ERRORS[name] = f"{type(exc).__name__}: {exc}"
        return None
    _IMPORT_ERRORS.pop(name, None)
    return module


# One slot: the module objects a resolution saw, and its result. get_quant_method
# runs once per layer; a declined serve must not re-hash sources per call.
# Keyed by module identity (the slot holds references, so ids cannot recycle).
_RESOLVED: list[Any] = [None, None]


def _supported_interface() -> tuple[_Interface, tuple[Any, ...]] | None:
    """The first inspected interface whose every source digest matches.

    None when the running vLLM matches none: the serve then loads the draft the
    stock way, without the saving, and the reasons are logged once.
    """
    names = (*(interface.glm_module for interface in _INTERFACES), *_COMMON_MODULES)
    seen = tuple(_import(name) for name in names)
    key, result = _RESOLVED
    if key is not None and all(a is b for a, b in zip(key, seen, strict=True)):
        return result
    result = _resolve()
    _RESOLVED[:] = [seen, result]
    return result


def _resolve() -> tuple[_Interface, tuple[Any, ...]] | None:
    common = tuple(_import(name) for name in _COMMON_MODULES)
    reasons = []
    for interface in _INTERFACES:
        glm = _import(interface.glm_module)
        missing = [name for name, module in zip((interface.glm_module, *_COMMON_MODULES),
                                                (glm, *common)) if module is None]
        if missing:
            reasons.append(f"{interface.name}: not importable: "
                           + ", ".join(f"{name} ({_IMPORT_ERRORS.get(name, 'absent')})"
                                       for name in missing))
            continue
        modules = (glm, *common)
        if getattr(glm, "_tessera_mtp_lifetime", False):
            return interface, modules
        try:
            _require_supported_sources(interface, *modules)
        except RuntimeError as exc:
            reasons.append(f"{interface.name}: {exc}")
            continue
        return interface, modules
    _log.warning(
        "Tessera MTP draft vocabulary saving absent: the running vLLM matches "
        "no inspected construction/load/share interface, so the draft loads "
        "the stock way (tessera#749). %s", "; ".join(reasons))
    return None


def _eligible(config: Any, config_module: str) -> bool:
    speculative = getattr(config, "speculative_config", None)
    draft = getattr(speculative, "draft_model_config", None)
    hf = getattr(draft, "hf_config", None)
    return (getattr(speculative, "method", None) == "mtp"
            and getattr(hf, "architectures", None) == ["Glm5NextMTPModel"]
            and type(getattr(config, "quant_config", None)).__module__ == config_module)


def _target_load(config: Any, target: Any, draft_heads: bool = True) -> _DraftLoad:
    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    if get_pp_group().world_size != 1 or getattr(config, "lora_config", None) is not None:
        raise RuntimeError("Tessera MTP vocabulary sharing requires PP=1 without LoRA")
    language = target.get_language_model() if hasattr(target, "get_language_model") else target
    embed: Any = getattr(getattr(language, "model", None), "embed_tokens", None)
    head: Any = getattr(language, "lm_head", None)
    draft = config.speculative_config.draft_model_config
    hf = draft.hf_config
    world, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    if world not in (1, 2):
        raise RuntimeError("Tessera MTP vocabulary sharing requires supported TP=1 or TP=2")
    # Only the vocabularies the interface intercepts must fit the placeholder
    # contract; a head stock never constructs in the draft is not ours to check.
    checked = ((embed, VocabParallelEmbedding),) + (((head, ParallelLMHead),) if draft_heads else ())
    embed_device: torch.device | None = None
    for module, cls in checked:
        # A head the checkpoint declared is a Tessera module (``head_route``),
        # and on discrete GPUs the target's untied ``embed_tokens`` may be a
        # prepared Tessera ``PinnedHostEmbedding``: stock sharing hands the
        # draft the target's module OBJECT, so what the placeholder contract
        # needs is the same vocabulary geometry, read off the prepared module
        # instead of a ``weight`` it no longer has.
        head_device = _tessera_head_device(module) if module is head else None
        pinned_device = _tessera_pinned_embed_device(module) if module is embed else None
        if type(module) is not cls or not (
                head_device is not None
                or pinned_device is not None
                or type(getattr(module, "quant_method", None)) is UnquantizedEmbeddingMethod):
            raise RuntimeError("Tessera MTP vocabulary sharing requires plain unquantized vocab "
                               "modules, a prepared pinned-host embedding, or a declared Tessera head")
        weight = getattr(module, "weight", None)
        padding = module.padding_size
        padded = -(-hf.vocab_size // padding) * padding
        if (padded % world or module.num_embeddings != hf.vocab_size
                or module.org_vocab_size != hf.vocab_size
                or module.embedding_dim != hf.hidden_size
                or module.tp_size != world or module.tp_rank != rank):
            raise RuntimeError("Tessera MTP incompatible target vocabulary shape/TP layout")
        if head_device is not None:
            if (getattr(module, "tessera_rows", None) != padded // world
                    or getattr(module, "tessera_columns", None) != hf.hidden_size):
                raise RuntimeError("Tessera MTP incompatible target vocabulary shape/TP layout")
            # No dtype check: the target already serves this object at its own
            # dtype, and sharing hands the draft the same object.
            if (getattr(module, "bias", None) is not None
                    or head_device.type not in ("cpu", "cuda")):
                raise RuntimeError("Tessera MTP incompatible target vocabulary dtype/device/layout")
            module_device = head_device
        elif pinned_device is not None:
            pg = module.pinned_gather
            part = padded // world
            expected_rows = min((rank + 1) * part, hf.vocab_size) - min(rank * part, hf.vocab_size)
            if (weight is not None
                    or pg.rows != expected_rows
                    or pg.columns != hf.hidden_size):
                raise RuntimeError("Tessera MTP incompatible target vocabulary shape/TP layout")
            if (pg.dtype != draft.dtype
                    or pinned_device.type not in ("cpu", "cuda")
                    or getattr(module, "bias", None) is not None
                    or (pg.rows > 0 and (pg._gather_weight is None
                                         or pg._gather_weight.device != pinned_device))):
                raise RuntimeError("Tessera MTP incompatible target vocabulary dtype/device/layout")
            module_device = pinned_device
        elif not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (padded // world, hf.hidden_size):
            raise RuntimeError("Tessera MTP incompatible target vocabulary shape/TP layout")
        elif (weight.layout != torch.strided or not weight.is_contiguous()
                or weight.dtype != draft.dtype or weight.device.type not in ("cpu", "cuda")
                or getattr(module, "bias", None) is not None):
            raise RuntimeError("Tessera MTP incompatible target vocabulary dtype/device/layout")
        else:
            module_device = weight.device
        if module is embed:
            embed_device = module_device
        elif module is head and embed_device != module_device:
            raise RuntimeError("Tessera MTP target vocabulary devices disagree")
    if hf.num_nextn_predict_layers <= 0 or hf.num_hidden_layers < 0:
        raise RuntimeError("Tessera MTP invalid draft layer range")
    return _DraftLoad(embed, head, hf.vocab_size, hf.hidden_size,
                      hf.num_hidden_layers, hf.num_nextn_predict_layers, config.quant_config,
                      draft_heads)


def _tessera_pinned_embed_device(module: Any) -> torch.device | None:
    """Read the target device from a prepared pinned-host embedding module."""
    method = getattr(module, "quant_method", None)
    pg = getattr(module, "pinned_gather", None)
    if (pg is not None
            and type(method).__module__.startswith("tessera.serving.")
            and type(method).__name__ == "PinnedHostEmbeddingMethod"
            and type(pg).__module__.startswith("tessera.serving.")
            and type(pg).__name__ == "PinnedHostEmbedding"
            and getattr(pg, "target_device", None) is not None):
        return torch.device(pg.target_device)
    return None


def _tessera_head_device(module: Any) -> torch.device | None:
    """Read the device from the dense method's prepared tensors."""
    from .head_route import HEAD_FAMILIES

    method = getattr(module, "quant_method", None)
    if (getattr(module, "tessera_family", None) in HEAD_FAMILIES
            and type(method).__module__.startswith("tessera.serving.")):
        devices = {tensor.device for _, tensor in method.resident_tensors(module)}
        if len(devices) != 1:
            raise RuntimeError("Tessera MTP requires a prepared head with resident tensors on one device")
        return devices.pop()
    return None


def _constructor(original: Any, *, head: bool) -> Any:
    signature = inspect.signature(original)

    class ConstructorMeta(type(original)):
        def __instancecheck__(cls, obj):
            return isinstance(obj, original)
        def __subclasscheck__(cls, sub):
            return issubclass(sub, original)

    class Constructor(original, metaclass=ConstructorMeta):
        _tessera_mtp_constructor = True

        def __new__(cls, *args, **kwargs):
            state = _LOAD.get()
            if state is None:
                return original(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            prefix = values.get("prefix")
            if prefix not in state.expected(head):
                # Other vocab constructions remain real; verified source and
                # exact counts below keep a changed construction fail-closed.
                return original(*args, **kwargs)
            if not state.accepts(values, head) or prefix in state.constructed:
                raise RuntimeError("Tessera MTP unsupported vocabulary constructor shape/interface")
            state.constructed.append(prefix)
            return _UnallocatedVocabulary()

    Constructor.__name__ = original.__name__
    Constructor.__qualname__ = original.__qualname__
    Constructor.__module__ = original.__module__
    Constructor.__signature__ = signature
    return Constructor


def _finalize_observation(draft, target, state):
    finalize = draft.__dict__.pop("_tessera_endpoint_finalize", None)
    if finalize is not None:
        try:
            finalize(draft, target, state.embedding, state.head)
        except Exception as exc:
            draft.__dict__.pop("_tessera_endpoint_load", None)
            draft._tessera_endpoint_error = f"{type(exc).__name__}: {exc}"


def _verify(draft: Any, state: _DraftLoad) -> None:
    inner = getattr(draft, "model", None)
    layers = getattr(inner, "layers", {})
    heads_shared = (getattr(draft, "lm_head", None) is state.head
                    and all(getattr(getattr(layer, "shared_head", None), "head", None) is state.head
                            for layer in layers.values()))
    if (set(state.constructed) != state.intercepted
            or getattr(inner, "embed_tokens", None) is not state.embedding
            or (state.draft_heads and not heads_shared)
            or len(layers) != state.layer_count
            or any(isinstance(module, _UnallocatedVocabulary) for module in draft.modules())):
        raise RuntimeError("Tessera MTP stock target sharing did not replace every vocabulary placeholder")


def _wrap_load(original: Any, *, returns_draft: bool, draft_heads: bool, config_module: str):
    @wraps(original)
    def load(self, target_model, *args, **kwargs):
        state = (_target_load(self.vllm_config, target_model, draft_heads)
                 if _eligible(self.vllm_config, config_module) else None)
        # Nested unrelated loads explicitly suspend the outer interception.
        token = _LOAD.set(state)
        try:
            result = original(self, target_model, *args, **kwargs)
            if state is not None:
                draft = result if returns_draft else self.model
                _verify(draft, state)
                _finalize_observation(draft, target_model, state)
            return result
        finally:
            _LOAD.reset(token)
    return load


def recognized_draft_interface() -> tuple[str, tuple[str, str] | None] | None:
    """The recognized GLM MTP draft interface: its class module and in-code rename.

    None when the running vLLM matches no inspected interface. The route census
    uses it to accept a stock draft class outside the eugr module (tessera#769).
    """
    with _INSTALL_LOCK:
        match = _supported_interface()
    return None if match is None else (match[0].glm_module, match[0].draft_load_rename)


def draft_load_rename() -> tuple[str, str] | None:
    """The recognized GLM MTP draft's in-code checkpoint rename, if it has one.

    None when the running vLLM matches no inspected interface (the draft lookup
    then refuses as it always did), or when the class declares its own mapper.
    """
    with _INSTALL_LOCK:
        match = _supported_interface()
    return None if match is None else match[0].draft_load_rename


def _qwen4_eligible(config: Any, config_module: str) -> bool:
    """A Tessera serve whose MTP draft is Qwen4ExpMTP with the target's own vocabularies.

    A dedicated draft embedding or tied embeddings are not the inspected
    construction; such a serve loads the draft the stock way.
    """
    speculative = getattr(config, "speculative_config", None)
    draft = getattr(speculative, "draft_model_config", None)
    text = getattr(draft, "hf_text_config", None)
    return (getattr(speculative, "method", None) == "mtp"
            and getattr(getattr(draft, "hf_config", None), "architectures", None)
            == [_QWEN4_DRAFT_ARCHITECTURE]
            and getattr(text, "mtp_use_dedicated_embeddings", None) is False
            and getattr(text, "tie_word_embeddings", None) is False
            and type(getattr(config, "quant_config", None)).__module__ == config_module)


def _qwen4_target_load(config: Any, target: Any, remap: Any) -> _Qwen4DraftLoad:
    """The target vocabulary modules a Qwen4ExpMTP draft shares, or raise.

    Modules, never weights: a Tessera head or embedding holds no ``weight``.
    The head is the one stock ``get_target_lm_head`` installs.
    """
    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if get_pp_group().world_size != 1 or getattr(config, "lora_config", None) is not None:
        raise RuntimeError("Tessera Qwen4 MTP vocabulary sharing requires PP=1 without LoRA")
    language = target.get_language_model() if hasattr(target, "get_language_model") else target
    embed = getattr(getattr(language, "model", None), "embed_tokens", None)
    head = getattr(language, "lm_head", None) or getattr(target, "lm_head", None)
    text = config.speculative_config.draft_model_config.hf_text_config
    if (not isinstance(embed, VocabParallelEmbedding) or head is None
            or embed.num_embeddings != text.vocab_size or embed.org_vocab_size != text.vocab_size
            or embed.embedding_dim != text.hidden_size
            or embed.tp_size != get_tensor_model_parallel_world_size()
            or embed.tp_rank != get_tensor_model_parallel_rank()):
        raise RuntimeError("Tessera Qwen4 MTP: the target vocabulary does not fit the draft's "
                           "construction, so the draft cannot share it")
    return _Qwen4DraftLoad(embed, head, text.vocab_size, text.hidden_size, remap)


def _verify_qwen4_sharing(draft: Any, state: _Qwen4DraftLoad) -> None:
    """Refuse unless stock replaced both placeholders with the target's own modules."""
    if (sorted(state.constructed) != ["", "lm_head"]
            or getattr(draft, "lm_head", None) is not state.head
            or getattr(getattr(draft, "model", None), "embed_tokens", None) is not state.embedding
            or any(isinstance(module, _UnallocatedVocabulary) for module in draft.modules())):
        raise RuntimeError("Tessera Qwen4 MTP: stock loading did not replace both vocabulary "
                           "placeholders with the target's head and embedding")


def _wrap_qwen4_load(original: Any, *, config_module: str, remap: Any) -> Any:
    @wraps(original)
    def load(self, target_model, *args, **kwargs):
        state = (_qwen4_target_load(self.vllm_config, target_model, remap)
                 if _qwen4_eligible(self.vllm_config, config_module) else None)
        token = _LOAD.set(state)
        try:
            draft = original(self, target_model, *args, **kwargs)
        finally:
            _LOAD.reset(token)
        if state is not None:
            _verify_qwen4_sharing(draft, state)
            _finalize_observation(draft, target_model, state)
        return draft
    return load


# One slot: the module objects a Qwen4 resolution saw, and whether they matched.
_QWEN4_RESOLVED: list[Any] = [None, None]


def _qwen4_modules() -> tuple[Any, ...] | None:
    """The pinned Qwen4 modules when every source digest matches, else None (logged once)."""
    seen = tuple(_import(name) for name in _QWEN4_MODULES)
    key, result = _QWEN4_RESOLVED
    if key is not None and all(a is b for a, b in zip(key, seen, strict=True)):
        return result
    reason, result = None, seen
    missing = [name for name, module in zip(_QWEN4_MODULES, seen) if module is None]
    if missing:
        reason = "not importable: " + ", ".join(missing)
    elif not getattr(seen[0], "_tessera_mtp_lifetime", False):
        try:
            for module, digest in zip(seen, _QWEN4_DIGESTS, strict=True):
                require_source_digest(module, digest)
        except RuntimeError as exc:
            reason = str(exc)
    if reason is not None:
        result = None
        _log.warning("Tessera Qwen4 MTP draft vocabulary sharing absent: the running vLLM is "
                     "not the inspected dae9b505a interface, so the draft loads the stock way "
                     "(tessera#2747). %s", reason)
    _QWEN4_RESOLVED[:] = [seen, result]
    return result


def _install_qwen4(config_module: str) -> None:
    modules = _qwen4_modules()
    if modules is None:
        return
    qwen4, speculator = modules[0], modules[1]
    if getattr(qwen4, "_tessera_mtp_lifetime", False):
        return
    for method, names in (
        (speculator.MTPSpeculator.load_draft_model,
         ("self", "target_model", "target_attn_layer_names")),
        (qwen4.Qwen4ExpMTP.load_weights, ("self", "weights")),
    ):
        if tuple(inspect.signature(method).parameters) != names:
            raise RuntimeError("Tessera Qwen4 MTP unsupported draft load signature")
    original_weights = qwen4.Qwen4ExpMTP.load_weights

    @wraps(original_weights)
    def load_weights(self, weights):
        state = _LOAD.get()
        if not isinstance(state, _Qwen4DraftLoad):
            return original_weights(self, weights)
        return original_weights(self, ((name, weight) for name, weight in weights
                                       if not state.shared(name)))

    qwen4.ParallelLMHead = _constructor(qwen4.ParallelLMHead, head=True)
    qwen4.VocabParallelEmbedding = _constructor(qwen4.VocabParallelEmbedding, head=False)
    qwen4.Qwen4ExpMTP.load_weights = load_weights
    speculator.MTPSpeculator.load_draft_model = _wrap_qwen4_load(
        speculator.MTPSpeculator.load_draft_model, config_module=config_module,
        remap=qwen4._remap_mtp_weight_name)
    qwen4._tessera_mtp_lifetime = True
    _log.info("Tessera Qwen4 MTP draft shares the target lm_head and embed_tokens "
              "(interface dae9b505a)")


def install_for_current_config(config_module: str) -> None:
    """Called during target construction, before either stock drafter loads."""
    from vllm import config as vllm_config

    getter = getattr(vllm_config, "get_current_vllm_config_or_none", None)
    current = getter() if getter is not None else None
    if _qwen4_eligible(current, config_module):
        with _INSTALL_LOCK:
            _install_qwen4(config_module)
        return
    if not _eligible(current, config_module):
        return
    with _INSTALL_LOCK:
        match = _supported_interface()
        if match is None:
            return
        interface, modules = match
        _install(interface, *modules, config_module=config_module)
        # tessera#777: the draft reads only its own shards. Its own digests and
        # flag: a loader mismatch declines the narrowing, never the saving above.
        from .mtp_draft_shards import install as install_draft_shards
        install_draft_shards(interface.name, modules[0], interface.draft_load_rename)


def _install(interface: _Interface, glm: Any, deepseek: Any, v1: Any, v2: Any, eagle: Any,
             vocab: Any, base_loader: Any, loader_utils: Any, *, config_module: str) -> None:
    if getattr(glm, "_tessera_mtp_lifetime", False):
        return
    _require_supported_sources(interface, glm, deepseek, v1, v2, eagle, vocab, base_loader,
                               loader_utils)
    for method, names in (
        (v1.SpecDecodeBaseProposer.load_model, ("self", "target_model")),
        (v2.MTPSpeculator.load_draft_model, ("self", "target_model", "target_attn_layer_names")),
        (glm.Glm5NextMTP.load_weights, ("self", "weights")),
    ):
        if tuple(inspect.signature(method).parameters) != names:
            raise RuntimeError("Tessera MTP unsupported draft load signature")
    original_weights = glm.Glm5NextMTP.load_weights

    @wraps(original_weights)
    def load_weights(self, weights):
        state = _LOAD.get()
        if state is None:
            return original_weights(self, weights)
        return original_weights(self, ((name, weight) for name, weight in weights
                                       if name not in state.shared_weights))

    glm.VocabParallelEmbedding = _constructor(glm.VocabParallelEmbedding, head=False)
    if interface.draft_heads:
        deepseek.ParallelLMHead = _constructor(deepseek.ParallelLMHead, head=True)
    glm.Glm5NextMTP.load_weights = load_weights
    v1.SpecDecodeBaseProposer.load_model = _wrap_load(
        v1.SpecDecodeBaseProposer.load_model, returns_draft=False,
        draft_heads=interface.draft_heads, config_module=config_module)
    v2.MTPSpeculator.load_draft_model = _wrap_load(
        v2.MTPSpeculator.load_draft_model, returns_draft=True,
        draft_heads=interface.draft_heads, config_module=config_module)
    glm._tessera_mtp_lifetime = True
    _log.info("Tessera MTP draft vocabulary saving installed for interface %s "
              "(intercepts: embed_tokens%s)", interface.name,
              ", per-layer shared_head.head" if interface.draft_heads else "")
