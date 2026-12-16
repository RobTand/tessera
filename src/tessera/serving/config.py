"""The vLLM quantization config a Tessera checkpoint selects.

A checkpoint with either registered Tessera quantization method is
routed here by vLLM's own dispatch, because ``register()`` registered this
class under that name.  There is no enable flag: the bytes decide.  What this
class does is read the sidecar (``config_groups``: one Tessera scheme per vLLM
module, plus ``ignore``), refuse anything no route serves at CONFIG PARSE time,
and hand each module to its route.

WHAT IT REFUSES, AND WHY LOUDLY.  Three refusals are deliberate and none of
them degrade to BF16:

* a ``LinearBase`` the checkpoint neither declares nor ignores.  A silent
  ``UnquantizedLinearMethod`` there would serve a BF16 tensor for a module the
  producer believed it had quantized -- a typo in one target name would be a
  silently different artifact, and the KL would look merely disappointing.
* a routed-MoE experts layer the checkpoint neither declares nor ignores, and
  one it declares with a DENSE scheme.  vLLM's own MoE layer takes
  ``UnquantizedFusedMoEMethod`` when a config returns ``None``, so ``None``
  here would serve uninitialised or BF16 expert memory rather than say no.
  A stack declared ``structure: routed_moe`` is served by ``moe_route``.
* tensor parallelism in a build with no unit slicer, or against an artifact
  whose own config does not say its bytes can be cut.  Not because the artifact
  is per-rank -- it is deliberately TP-agnostic, one whole unit per role, and
  the loader cuts it at load (``sharding``) -- but because the cut needs
  ``tessera.slicing.slice_unit`` in the build AND a wire that can express a
  shard.  The second is read off the checkpoint (``tp_agnostic``, derived by
  the exporter from the schema minor it wrote at) rather than assumed of every
  artifact, and a checkpoint that declares nothing is refused above one rank
  (tessera#328).  Where the slicer IS present, as it is here,
  ``tp_size > 1`` is no longer refused wholesale: the route refuses the one
  AXIS its decoders cannot start from, at ``create_weights``, off the
  ``sharding.ROUTE_TP_AXES`` table.  A refusal, never "every rank holds the
  whole weight".

  A world size is ATTESTED up to ``max_world_size`` and ATTEMPTED above it.
  The packaged ``runtime_contract.json`` gives each family its own
  ``max_world_size``, above 1 only where the unit names the world-size receipt
  that covers it (two-rank serves, a route trace per rank, a single-rank KL);
  what it publishes beside that is ``loader_axes``, which is what the loader
  DOES.  Two different questions, two machine-readable fields, and a producer
  may gate on either.

For routed experts, ``get_quant_method`` selects the builder from
``scheme.MOE_BUILDERS``. FP8 and BF16 share the native WINDOW dispatcher.
NVFP4 uses its native W4A4 builder. An explicit ``ignore`` entry lets vLLM
load the original expert weights. Check ``lane_eligibility`` in the packaged
contract for the exact combinations with serving evidence.

MoE AND PARALLELISM. Expert parallelism assigns whole expert units; tensor
parallelism inside an expert partitions gate/up rows and down columns. The
existing dense unit slicer can express these cuts, but the production expert
builder refuses TP/EP above one and does not call that slicer. The separate
explicit ``ResearchSelectedMoeConfig(expected_tensor_parallel_size=2)`` path
uses it for rank-local packed expert ownership; production MoE TP remains
unqualified.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
from typing import Any, Mapping, get_args

import torch

from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)

from ..structure import EMBED_PLACEMENTS, STRUCTURE_TIED_VOCAB
from ..vocab_geometry import VOCAB_OWNER
from ..activation_operators import activation_quant_method_for_operators, require_rank_operator_agreement
from ..metadata import SUPPORTED_QUANT_METHODS, passthrough_quant_method, requires_input_global_scale
from . import backend, stock_interface
from .contract import construction_entry
from .compile_identity import declare_compile_identity, note_traced_dispatch
from .lane import build_tessera_method, serve_mode
from .scheme import (STRUCTURE_DENSE, STRUCTURE_EMBEDDING, STRUCTURE_ROUTED_MOE, TESSERA_MODE_ENV, is_tessera_scheme,
                     validate_tessera_scheme)
from .sharding import require_a_cutter, require_a_cuttable_artifact

__all__ = ["TesseraConfig", "QUANT_METHOD"]

QUANT_METHOD = SUPPORTED_QUANT_METHODS[0]
_UNSET = object()


#: Names vLLM has used for its routed-experts layer.  A SEED, not the gate:
#: each is imported tolerantly below (a missing name is not an error), and
#: the namespace scan beside it covers what no seed can -- the next rename.
#: Kept because ``isinstance`` against the actual objects is the one check
#: that survives a move: a class defined outside the MoE module but
#: re-exported from it has another ``__module__`` and only the import finds
#: it.
_MOE_SEED_NAMES = ("RoutedExperts", "FusedMoE", "SharedFusedMoE")


def _compile_digest(value: Mapping) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _resolve_passthrough_quant_config(passthrough_cfg, hf_config=None):
    """Use vLLM's override order. A custom method can claim a stock checkpoint."""
    from vllm.model_executor.layers import quantization

    resolved = passthrough_quant_method(passthrough_cfg)
    builtins = get_args(getattr(quantization, "QuantizationMethods", None))
    methods = (name for name in quantization.QUANTIZATION_METHODS if name not in SUPPORTED_QUANT_METHODS)
    for name in sorted(methods, key=lambda name: name in builtins):
        try:
            cls = quantization.get_quantization_config(name)
        except (ImportError, NotImplementedError):
            if name == resolved:
                raise
            continue
        probe = cls.override_quantization_method
        params = inspect.signature(probe).parameters
        accepts_hf = "hf_config" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
        kwargs = {"hf_config": hf_config} if accepts_hf else {}
        override = probe(copy.deepcopy(passthrough_cfg), None, **kwargs)
        if override is not None and override != "":
            resolved = passthrough_quant_method({"quant_method": override})
            break
    inner = quantization.get_quantization_config(resolved).from_config(copy.deepcopy(passthrough_cfg))
    if isinstance(inner, TesseraConfig):
        raise ValueError(f"passthrough_quantization_config method {resolved!r} returned a TesseraConfig")
    return inner


def _apply_passthrough_mapper(inner, mapper):
    apply = getattr(inner, "apply_vllm_mapper", None)
    if apply is not None:
        apply(mapper)


def _require_qwen4_gdn(mapper, targets):
    """Check the config mapper and the stacked mapper that reads the actual wire."""
    from vllm.config import get_current_vllm_config_or_none
    from .glm53_graphs import QWEN4_ARCHITECTURES, _architectures

    architectures = _architectures(get_current_vllm_config_or_none())
    owners = [name for name in targets if name.endswith((".in_proj_qkvz", ".in_proj_ba"))]
    if architectures and architectures.isdisjoint(QWEN4_ARCHITECTURES):
        return
    if not architectures and not owners:
        return

    image = construction_entry(["Qwen4MoeForConditionalGeneration"])["runtime"]["image"]
    modules, error = stock_interface.import_modules((
        "vllm.models.qwen4_exp.nvidia.model",
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    ))
    try:
        if modules is None:
            raise ValueError(error)
        model, attention = modules
        loader = model.Qwen4ExpModel.hf_to_vllm_mapper
        wires = {"layers.0.linear_attn.in_proj_qkvz.wire_bytes"}
        for name in owners:
            wire = name + ".wire_bytes"
            wires.add(wire.removeprefix("model.language_model."))
            mapped = mapper.apply_list([name])
            if len(mapped) != 1 or mapper.apply_list([wire]) != [mapped[0] + ".wire_bytes"]:
                raise ValueError(f"the vLLM mapper must keep {wire} on its fused owner")
        for wire in sorted(wires):
            if mapper.apply_list([wire]) != [wire] or loader._map_name_with_shard(wire) != (wire, None):
                raise ValueError(f"the vLLM mapper must preserve {wire} without a shard")
        digest = stock_interface.source_digest(attention)
        if digest != "7638d3f7772e26f2b3e68e7b1d600cbe6bfcf473e39ba6b2989a594f0045826e":
            raise ValueError(f"unreviewed qwen_gdn_linear_attn source digest {digest!r}")
    except Exception as exc:
        raise ValueError(f"Qwen4 GDN requires the patched serving image {image}. {exc}") from exc


def _track_dispatch(method):
    """Give the loaded route a sink for the launch it selects."""
    if hasattr(method, "note_dispatch"):
        method.note_dispatch = note_traced_dispatch
    return method


def _lm_head_class():
    """vLLM's ``ParallelLMHead``, or ``None`` on a build without the module."""
    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    except Exception:  # noqa: BLE001 -- a build without it has no head to route
        return None
    return ParallelLMHead if isinstance(ParallelLMHead, type) else None


def _moe_layer_classes() -> tuple:
    """vLLM's routed-experts layer classes, derived from the module that owns them.

    The union of the seed names above (tolerant imports -- whatever a build
    renamed or moved, the object itself is what ``isinstance`` needs) and
    every ``torch.nn.Module`` subclass the MoE module's namespace carries:
    0.28 calls it ``RoutedExperts``, older builds called it ``FusedMoE``, and
    whatever a later build adds is picked up without an edit here.  Two
    exclusions, both load-bearing: ``torch.nn.Module`` itself (everything is
    an instance of it) and ``LinearBase`` subclasses (a linear layer the
    module merely imports belongs to the Linear branch, and matching it here
    would refuse every declared Linear as an expert).
    """
    try:
        from vllm.model_executor.layers import fused_moe as _moe
    except Exception:  # noqa: BLE001 -- a build without the MoE package
        return ()
    try:
        from vllm.model_executor.layers.linear import LinearBase
    except Exception:  # noqa: BLE001 -- unreachable where the gate runs
        LinearBase = None  # type: ignore[assignment]
    classes: list = []
    for name in _MOE_SEED_NAMES:
        obj = getattr(_moe, name, None)
        if isinstance(obj, type) and obj not in classes:
            classes.append(obj)
    for name in dir(_moe):
        obj = getattr(_moe, name, None)
        if not isinstance(obj, type) or obj is torch.nn.Module or obj in classes:
            continue
        if not issubclass(obj, torch.nn.Module):
            continue
        if LinearBase is not None and issubclass(obj, LinearBase):
            continue
        classes.append(obj)
    return tuple(classes)


def _moe_class_names() -> frozenset:
    """The names of the imported MoE layer classes, generated, not maintained.

    Catches a subclass defined in another module that carries one of these
    names (a version rename, a downstream subclass): the set follows the
    imports above, so it cannot go stale beside them the way a hand-written
    frozenset did.
    """
    return frozenset(c.__name__ for c in _moe_layer_classes())


def _looks_like_moe_layer(layer: torch.nn.Module) -> bool:
    """Fail-closed backstop for a renamed or moved MoE layer.

    Neither the module scan nor the generated name set can know a class name
    vLLM has not shipped yet; without this, such a layer is not a LinearBase
    and control reaches ``return None`` -- vLLM's silent unquantized MoE
    fallback, the outcome this branch exists to prevent.  A layer whose type
    name says MoE or expert refuses instead.  Narrow on purpose: it fires on
    layers (``torch.nn.Module`` instances) only, so the LM head, embeddings
    and attention keep vLLM's own default, and an explicit ``ignore`` still
    wins at the call site (a declared-BF16 expert stack is an answer, not a
    fallback).
    """
    return isinstance(layer, torch.nn.Module) and (
        "moe" in type(layer).__name__.lower() or "expert" in type(layer).__name__.lower())


def _bind_scheme(scheme, target, platform):
    """Give route builders a single operator and the checkpoint's scale requirement."""
    declared = validate_tessera_scheme(scheme, target, platform=platform)
    bound = dict(scheme, activation_contract=declared["activation_contract"])
    bound.pop("load_input_global_scale", None)
    if bindings := bound.pop("activation_operators", None):
        bound["load_input_global_scale"] = requires_input_global_scale(bindings)
        if declared["structure"] == STRUCTURE_TIED_VOCAB and platform.startswith("gfx"):
            bound.pop("native_library", None)
        if declared["structure"] == STRUCTURE_ROUTED_MOE:
            bound["native_library"] = declared["native_library"]
            bound["groups"] = {name: {k: v for k, v in group.items()
                                      if k not in ("activation_contract", "activation_operators")}
                               for name, group in scheme["groups"].items()}
    return bound


def _check_rank_operators(group, local):
    if group.world_size == 1:
        return
    peers = [None] * group.world_size
    torch.distributed.all_gather_object(peers, local, group=group.cpu_group)
    for name in sorted(set().union(*peers)):
        require_rank_operator_agreement(name, [rank.get(name) for rank in peers])


class TesseraConfig(QuantizationConfig):
    """Dispatch declared projections, routed experts and input embeddings for both Tessera checkpoint methods."""

    def __init__(self, config_groups: Mapping[str, Any], ignore: tuple[str, ...],
                 full_config: Mapping[str, Any]):
        super().__init__()
        self._full_config = dict(full_config)
        source = full_config.get("passthrough_quantization_config")
        if source is not None:
            passthrough_quant_method(source)
        # Keep an immutable checkpoint snapshot across model and mapper changes.
        self._source_passthrough_config = json.dumps(source) if source is not None else None
        self._passthrough_config = None
        self._passthrough_hf_config = _UNSET
        self._passthrough_mappers: list = []
        self.ignore = tuple(str(i) for i in ignore)
        self.target_scheme: dict[str, dict] = {}
        self._portable = {}
        self._platform = None
        operators = set()
        for name, group in config_groups.items():
            scheme = group.get("scheme")
            targets = [str(t) for t in group.get("targets", ())]
            if not is_tessera_scheme(scheme):
                raise ValueError(
                    f"config group {name!r} is not a Tessera scheme: this plugin reads "
                    "'tessera' checkpoints only, and a group it cannot read is a checkpoint "
                    "written for another runtime, not a group to skip")
            if not targets:
                raise ValueError(f"config group {name!r} names no target")
            if "activation_operators" in scheme and self._platform is None:
                self._platform = backend.platform_of_this_process() or ""
            for target in targets:
                if target in self.target_scheme:
                    raise ValueError(f"target {target!r} is declared by two config groups")
                self.target_scheme[target] = _bind_scheme(scheme, target, self._platform)
                if bindings := scheme.get("activation_operators"):
                    self._portable[target] = copy.deepcopy(scheme)
                    operators.update(bindings.values())
                else:
                    operators.add(self.target_scheme[target]["activation_contract"])
        required = activation_quant_method_for_operators(operators)
        if (self._portable or required != QUANT_METHOD) and full_config.get("quant_method", QUANT_METHOD) != required:
            raise ValueError(f"activation_contract selections {sorted(operators)} require quant_method {required!r}")
        self._check_overlap()
        # Where each passthrough input embedding is served, by checkpoint module name.
        placement = full_config.get("embed_placement", {})
        if not isinstance(placement, Mapping) or any(
                type(owner) is not str or not owner or value not in EMBED_PLACEMENTS
                for owner, value in placement.items()):
            raise ValueError(f"embed_placement must map module names to one of {EMBED_PLACEMENTS}, got {placement!r}")
        if overlap := sorted(set(placement) & set(self.target_scheme)):
            raise ValueError(f"embed_placement names {overlap}, which config_groups declares quantized")
        # A plain dict: vLLM pickles the quant config to its workers.
        self._source_embed_placement = dict(placement)
        self.embed_placement: dict[str, str] = dict(placement)
        self._tied_scheme = self.target_scheme.get(VOCAB_OWNER, {})
        if self._tied_scheme.get("structure") != STRUCTURE_TIED_VOCAB:
            self._tied_scheme = None
        if self._tied_scheme and ("lm_head" in self.target_scheme or "lm_head" in self.ignore):
            raise ValueError("tied_vocab cannot have an independent or ignored lm_head")
        # vLLM's stock MTP proposer reuses the target quant_config object and
        # asks its draft model class to apply a second name mapper. Keep the
        # checkpoint namespace immutable across those calls: feeding body-
        # mapped names to the draft mapper loses the source prefix forever.
        self._source_target_scheme = dict(self.target_scheme)
        self._source_ignore = self.ignore
        self._mapped_views: list[tuple[dict[str, dict], tuple[str, ...]]] = [
            (self.target_scheme, self.ignore)]
        self._mapped_origins: list[dict[str, str]] = [
            {target: target for target in self.target_scheme}]
        self._target_origins: dict[str, str] = self._mapped_origins[0]
        self._body_mapper = None
        self._draft_rename_resolved = False
        # Resolve the residency HERE, at config parse, so an unset or misspelt
        # mode is one clear message before any weight is touched.
        self._mode = serve_mode()
        self._research_selected_moe = None
        if "research_selected_moe" in full_config:
            from .moe_route import ResearchSelectedMoeConfig

            self._research_selected_moe = ResearchSelectedMoeConfig.from_checkpoint(
                full_config["research_selected_moe"])
            self._research_selected_moe.require_targets(self.target_scheme, self._mode)
        self._declared = False

    def _check_overlap(self) -> None:
        overlap = sorted(set(self.ignore) & set(self.target_scheme))
        if overlap:
            raise ValueError(
                f"targets {overlap} are both declared and ignored; one of the two is a mistake")

    def _ensure_passthrough_config(self):
        from vllm.config import get_current_vllm_config_or_none

        current = get_current_vllm_config_or_none()
        hf_config = getattr(getattr(current, "model_config", None), "hf_config", None)
        if hf_config is None and self._passthrough_config is not None:
            hf_config = self._passthrough_hf_config
        if hf_config is not self._passthrough_hf_config:
            inner = _resolve_passthrough_quant_config(json.loads(self._source_passthrough_config), hf_config)
            for mapper in self._passthrough_mappers:
                _apply_passthrough_mapper(inner, mapper)
            self._passthrough_config = inner
            self._passthrough_hf_config = hf_config
        packed = self.__dict__.get("packed_modules_mapping")
        if packed is not None:
            self._passthrough_config.packed_modules_mapping = packed
        return self._passthrough_config

    def __getattr__(self, name: str):
        if name.startswith("_") or self.__dict__.get("_source_passthrough_config") is None:
            raise AttributeError(name)
        return getattr(self._ensure_passthrough_config(), name)

    # -- checkpoint names are not module names ----------------------------
    def apply_vllm_mapper(self, hf_to_vllm_mapper) -> None:
        """Translate the checkpoint's module names into the ones vLLM builds.

        vLLM supplies the rename rules for the checkpoint namespace.
        The Qwen4 loader also uses stacked rules that can assign a shard to a fused wire.
        Check both mappers before changing the body view. Refuse lost or colliding targets.

        The stock MTP proposer passes the same quant config object to its
        draft class after the body class has applied a different mapper. Each
        call therefore starts from the immutable checkpoint declarations and
        records a separate module-space view. The first mapped view remains
        the public body table; the guarded MTP lookup can select one draft
        view without rewriting the body lookup or source identities.
        """
        if self._body_mapper is None:
            _require_qwen4_gdn(hf_to_vllm_mapper, (*self._source_target_scheme, *self._source_ignore))

        def mapped(target: str) -> str:
            if "." not in target or target.startswith("re:"):
                return target          # a module class name or a regex, not a path
            out = hf_to_vllm_mapper.apply_list([target])
            if not out:
                raise ValueError(
                    f"the model's hf_to_vllm_mapper drops {target!r}, so the runtime builds no "
                    "module for a name this checkpoint declares. Either the checkpoint was "
                    "written for a different architecture or the wire is dead weight; both are "
                    "refusals, not warnings.")
            return out[0]

        def weight_owner(owner: str, what: str) -> str:
            # An input embedding is mapped by its weight, as the loader maps it, so a
            # dotless owner (``embed`` -> ``model.embed_tokens``) takes the model's rules.
            out = hf_to_vllm_mapper.apply_list([owner + ".weight"])
            if len(out) != 1 or not out[0].endswith(".weight") or out[0] == ".weight":
                raise ValueError(f"the model's hf_to_vllm_mapper maps the {what} {owner}.weight to {out}: "
                                 "not one <module>.weight")
            return out[0].removesuffix(".weight")

        declared: dict[str, dict] = {}
        origin: dict[str, str] = {}
        for target, scheme in self._source_target_scheme.items():
            if scheme.get("structure") == STRUCTURE_EMBEDDING:
                name = weight_owner(target, "declared embedding")
                # The loader maps the wire tensor, not the weight: both must reach one module.
                wire = hf_to_vllm_mapper.apply_list([target + ".wire_bytes"])
                if wire != [name + ".wire_bytes"]:
                    raise ValueError(
                        f"the model's hf_to_vllm_mapper maps {target}.weight to {name}.weight but "
                        f"{target}.wire_bytes to {wire}, not [{name + '.wire_bytes'!r}]: the loader would not "
                        f"deliver the declared wire to {name}")
            else:
                name = mapped(target)
            if name in declared:
                raise ValueError(
                    f"{origin[name]!r} and {target!r} both map to the module {name!r}: one vLLM "
                    "module cannot take two Tessera wires")
            declared[name] = scheme
            origin[name] = target
        placed: dict[str, str] = {}
        for owner in self._source_embed_placement:
            name = weight_owner(owner, "placed embedding")
            if name in placed.values() or name in declared:
                raise ValueError(f"the model's hf_to_vllm_mapper maps the placed embedding {owner}.weight to "
                                 f"{[name + '.weight']}, which another placement or declared target names")
            placed[owner] = name
        # ``dict.fromkeys`` keeps the order and drops the duplicates two
        # checkpoint names can become; unlike a declared target, a doubly-named
        # ignore is harmless.
        ignored = tuple(dict.fromkeys(placed[i] if i in placed else mapped(i) for i in self._source_ignore))
        overlap = sorted(set(ignored) & set(declared))
        if overlap:
            raise ValueError(
                f"targets {overlap} are both declared and ignored; one of the two is a mistake")
        view = (declared, ignored)
        if not any(view == existing for existing in self._mapped_views):
            self._mapped_views.append(view)
            self._mapped_origins.append(origin)
        if self._body_mapper is None:
            # The target model is configured first in the stock engine. Keep
            # its public tables stable while the draft adds a second view.
            if self._source_passthrough_config is not None:
                _apply_passthrough_mapper(self._passthrough_config, hf_to_vllm_mapper)
                self._passthrough_mappers.append(hf_to_vllm_mapper)
            self.target_scheme, self.ignore = view
            self._target_origins = origin
            self._body_mapper = hf_to_vllm_mapper
            self.embed_placement = {placed[owner]: value for owner, value in self._source_embed_placement.items()}

    # -- vLLM's QuantizationConfig contract -------------------------------
    @classmethod
    def get_name(cls) -> str:
        return QUANT_METHOD

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        # The two quantized routes quantize the activation themselves and ask
        # ``torch._scaled_mm`` for a bf16 output; the BF16 route consumes this
        # dtype directly.  Either way bf16 in, bf16 out.
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        """Return the NVIDIA capability floor that the plugin declares to vLLM.

        Loaders check route-specific requirements. ``runtime_contract.json``
        records which routes have serving evidence on each platform.
        """
        from ..e4m3_operands import CUDA_PLUGIN_MIN_CAPABILITY

        return CUDA_PLUGIN_MIN_CAPABILITY

    @staticmethod
    def get_config_filenames() -> list[str]:
        # The whole declaration lives in config.json's quantization_config.
        return []

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "TesseraConfig":
        method = str(config.get("quant_method", ""))
        if method not in SUPPORTED_QUANT_METHODS:
            raise ValueError(
                f"quantization_config.quant_method is {method!r}; expected one of {SUPPORTED_QUANT_METHODS}")
        groups = config.get("config_groups")
        if not isinstance(groups, Mapping) or not groups:
            raise ValueError(
                "a Tessera checkpoint declares its wires in quantization_config.config_groups")
        return cls(groups, tuple(config.get("ignore", ())), config)

    # -- dispatch ----------------------------------------------------------
    def _require_a_cutter(self, prefix: str) -> None:
        """Refuse a TP group this BUILD, or these BYTES, cannot cut a unit for.

        Two whole-file questions, asked once at method construction rather than
        at the first forward of every module, and neither is the per-axis one:

        * **This build.**  ``sharding.require_a_cutter``.  The cutter --
          ``tessera.slicing.slice_unit``, which records the trellis state a
          sliced row starts from -- has landed, so this is no longer "one rank
          only"; it is kept because a build WITHOUT the slicer must still
          refuse rather than serve rank 0's whole unit to every rank.
        * **These bytes.**  ``sharding.require_a_cuttable_artifact``, reading
          the checkpoint's own declaration out of the config vLLM handed this
          class (``self._full_config``, which until tessera#328 was retained
          and never read).  The ARTIFACT is TP-agnostic and stays so -- a unit
          is encoded once, whole, and a rank takes its slice at load
          (``sharding``) -- but *that is a property of the wire it was written
          at*, not a standing promise, so it is read off the artifact instead
          of assumed of every artifact.  A checkpoint that declares neither
          ``tp_agnostic`` nor ``schema_minor`` is refused above one rank: it
          predates the declaration and does not get to claim it.

        The narrower question -- which AXIS this route's decoders can start from
        -- is not answerable here: the axis is derived from the sizes vLLM asks
        for, which arrive at ``create_weights``.  Each route asks it there
        (``sharding.require_axis_supported``), off the same
        ``sharding.ROUTE_TP_AXES`` table the packaged contract publishes.

        WHAT IS NOT CLAIMED.  A world size above ``max_world_size`` is
        something this build ATTEMPTS, not something it has served:
        ``runtime_contract.json`` gives each family a ``max_world_size``, above
        1 only on the world-size receipt that unit names, and nothing wider.
        That is the same status a rung with no ``lane_eligibility`` cell has --
        unattested, which is honest, and not a refusal.  What the CONTRACT
        publishes about tensor parallelism is a different question: since the
        world above one is attested it publishes the loader's KV-head
        replication rule too (tessera#330, ``kv_head_replication``).  This gate
        reads the ARTIFACT, which is a statement about bytes and is derived
        from them.
        """
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size

            world = int(get_tensor_model_parallel_world_size())
        except Exception:  # noqa: BLE001 -- no parallel state: a bare test build
            return
        require_a_cutter(prefix, world)
        require_a_cuttable_artifact(prefix, world, self._full_config)

    def _declare_once(self) -> None:
        if self._declared:
            return
        if self._portable:
            from vllm import distributed

            # A worker can inherit a config parsed on a different device. All mapped views share these dicts.
            platform = backend.platform_of_this_process() or ""
            if platform != self._platform:
                for name, scheme in self._portable.items():
                    bound = _bind_scheme(scheme, name, platform)
                    self._source_target_scheme[name].clear()
                    self._source_target_scheme[name].update(bound)
                self._platform = platform
            state = getattr(distributed, "parallel_state", None)
            if torch.distributed.is_initialized() and getattr(state, "model_parallel_is_initialized", lambda: True)():
                local = {name: self._source_target_scheme[name]["activation_contract"] for name in self._portable}
                _check_rank_operators(distributed.get_tp_group(), local)
                routed = {name: op for name, op in local.items()
                          if self._portable[name].get("structure") == STRUCTURE_ROUTED_MOE}
                if routed:
                    _check_rank_operators(distributed.get_ep_group(), routed)
        contracts = {name: scheme["activation_contract"] for name, scheme in self._source_target_scheme.items()}
        facts = {"serve_mode": self._mode, "activation_contracts": _compile_digest(contracts)}
        if self._research_selected_moe is not None:
            facts["research_selected_moe"] = _compile_digest(self._research_selected_moe.as_checkpoint())
        declare_compile_identity(**facts)
        self._declared = True

    def _adopt_draft_load_rename(self) -> None:
        """The draft view a GLM MTP class that renames in code never hands us.

        vLLM gives a quant config the model class's ``hf_to_vllm_mapper``. The
        nightly-20260929 ``Glm5NextMTP`` declares none: its ``load_weights``
        strips ``model.language_model.`` to ``model.`` itself, so the draft's
        module-space view never arrives and every draft Linear would refuse as
        undeclared (tessera#749). Only an interface recognized by source digest
        (``mtp_draft_lifetime._INTERFACES``) names that rule; any other runtime
        leaves the lookup to refuse exactly as before. The body view must exist
        first, so this never becomes the public body table.
        """
        from vllm.config import get_current_vllm_config_or_none

        current = get_current_vllm_config_or_none()
        speculative = getattr(current, "speculative_config", None)
        draft = getattr(speculative, "draft_model_config", None)
        if (getattr(speculative, "method", None) != "mtp"
                or getattr(getattr(draft, "hf_config", None), "architectures", None)
                != ["Glm5NextMTPModel"]):
            return
        from .mtp_draft_lifetime import draft_load_rename
        from .weights_mapper import PrefixRename

        # Resolved once per config: a declined interface stays declined, and an
        # adopted view is not appended twice.
        self._draft_rename_resolved = True
        rename = draft_load_rename()
        if rename is not None:
            self.apply_vllm_mapper(PrefixRename(*rename))

    def _qwen4_mtp_lookup(self, prefix: str) -> tuple[str, dict[str, dict], tuple[str, ...]] | None:
        """A Qwen4ExpMTP draft layer's module, resolved to the checkpoint name it ignores.

        vLLM builds the draft's layer ``i`` at ``mtp.layers.{num_hidden_layers + i}``
        while the checkpoint ignores ``mtp.layers.{i}`` (tessera#2738,
        ``weights_mapper.qwen4_mtp_source_prefix``). Fail closed: only inside the
        draft's own construction (vLLM's current config is the ``Qwen4ExpMTP``
        draft under method ``mtp``) and only inside its speculative layer range.
        The draft layer may be a declared Tessera wire (tessera#2747: a quantized
        draft) or an ignored pass-through module, under its checkpoint spelling or,
        as written, its runtime spelling. Exactly one of those four declarations
        may own it: two are refused by name. None returns None and the caller
        refuses as before.
        """
        if not prefix.startswith("mtp.layers."):
            return None
        from vllm.config import get_current_vllm_config_or_none
        from .weights_mapper import qwen4_mtp_source_prefix

        current = get_current_vllm_config_or_none()
        if getattr(getattr(current, "speculative_config", None), "method", None) != "mtp":
            return None
        model = getattr(current, "model_config", None)
        text = getattr(model, "hf_text_config", None)
        source = qwen4_mtp_source_prefix(
            prefix, architectures=getattr(getattr(model, "hf_config", None), "architectures", None),
            first_layer=getattr(text, "num_hidden_layers", None),
            count=getattr(text, "mtp_num_hidden_layers", None))
        if source is None:
            return None
        owners = [(name, kind) for name in dict.fromkeys((prefix, source))
                  for kind, table in (("wire", self.target_scheme), ("ignore", self.ignore))
                  if name in table]
        if len(owners) > 1:
            raise ValueError(
                f"tessera Qwen4 MTP draft module {prefix!r} has {len(owners)} declarations "
                f"{owners}; one module takes exactly one")
        return (owners[0][0], self.target_scheme, self.ignore) if owners else None

    def _module_lookup(self, prefix: str) -> tuple[str, dict[str, dict], tuple[str, ...]]:
        """Resolve only the stock GLM MTP draft's model-owned block insertion.

        The Qwen4ExpMTP draft's shifted layer index is resolved first, by
        :meth:`_qwen4_mtp_lookup` (tessera#2738).

        vLLM gives ``apply_vllm_mapper`` only a name mapper, not its model
        class, and calls it before installing the current model-construction
        context. Here ``get_quant_method`` has that context and can require
        the actual MTP draft architecture and speculative layer range. The
        lookup key is in vLLM's mapped declaration namespace; the caller keeps
        ``prefix`` itself for the builder, loader, and route telemetry.

        One draft Linear reaches here under either of two spellings. A runtime
        whose ``Glm5NextMultiTokenPredictorLayer`` hands its decoder layer
        ``f"{prefix}.mtp_block"`` names it ``model.layers.N.mtp_block.<rest>``.
        The pinned image hands the decoder layer its bare ``prefix``, so the
        same Linear arrives as ``model.layers.N.<rest>`` while ``named_modules``
        still inserts ``mtp_block``. Both resolve against the draft's view,
        under the same guards, and only one spelling may be declared.
        """
        blocked = ".mtp_block." in prefix
        if self._body_mapper is not None and not self._draft_rename_resolved:
            self._adopt_draft_load_rename()
        qwen4 = self._qwen4_mtp_lookup(prefix)
        if qwen4 is not None:
            return qwen4
        if not blocked and (prefix in self.target_scheme or prefix in self.ignore
                            or len(self._mapped_views) < 2):
            # The body view owns it, or there is no second view to consult.
            return prefix, self.target_scheme, self.ignore
        from vllm.config import get_current_vllm_config_or_none
        from .weights_mapper import glm5next_mtp_module_prefix

        current = get_current_vllm_config_or_none()
        speculative = getattr(current, "speculative_config", None)
        if getattr(speculative, "method", None) != "mtp":
            return prefix, self.target_scheme, self.ignore
        draft = getattr(speculative, "draft_model_config", None)
        hf = getattr(draft, "hf_config", None)
        text = getattr(draft, "hf_text_config", None)
        architectures = getattr(hf, "architectures", None)
        if (architectures != ["Glm5NextMTPModel"]
                or getattr(text, "model_type", None) != "glm5_next_text"):
            return prefix, self.target_scheme, self.ignore
        candidate = prefix.replace(".mtp_block.", ".", 1) if blocked else prefix
        mapped = glm5next_mtp_module_prefix(
            candidate, architecture=architectures[0],
            first_layer=getattr(text, "num_hidden_layers", None),
            count=getattr(text, "num_nextn_predict_layers", None))
        if mapped is None or (blocked and mapped != prefix):
            return prefix, self.target_scheme, self.ignore
        views = [(declared, ignored) for declared, ignored in self._mapped_views
                 if candidate in declared or candidate in ignored]
        if not views:
            return prefix, self.target_scheme, self.ignore
        if len(views) != 1:
            raise ValueError(
                f"tessera MTP target {prefix!r} has {len(views)} mapped namespace owners")
        if any(mapped in declared or mapped in ignored
               for declared, ignored in self._mapped_views):
            raise ValueError(
                f"tessera MTP target {prefix!r}: the declaration {mapped!r} collides with "
                f"mapped declaration {candidate!r}; one module cannot have two owners")
        return candidate, *views[0]

    def embed_placement_for(self, prefix: str) -> str | None:
        """The declared placement of the input embedding at ``prefix``, or None (the automatic rule)."""
        return self.embed_placement.get(self._module_lookup(prefix)[0])

    def _source_target_for(self, target_scheme: dict[str, dict], lookup_prefix: str) -> str:
        """Original checkpoint target name for ``lookup_prefix`` before any vLLM rename."""
        for (declared, _ignored), origin in zip(self._mapped_views, self._mapped_origins):
            if declared is target_scheme:
                return origin.get(lookup_prefix, lookup_prefix)
        return self._target_origins.get(lookup_prefix, lookup_prefix)

    def get_quant_method(self, layer: torch.nn.Module,
                         prefix: str) -> QuantizeMethodBase | None:
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from .glm53_graphs import install_for_current_config as install_glm53_graphs
        from .mhc_fusion import install_mhc_fusion
        from .mtp_draft_lifetime import install_for_current_config

        install_for_current_config(__name__)
        try:
            from vllm.config import get_current_vllm_config_or_none
        except ImportError:
            pass
        else:
            if (current := get_current_vllm_config_or_none()) is not None:
                install_mhc_fusion(current)
        install_glm53_graphs()
        if self._portable:
            self._declare_once()
        lookup_prefix, target_scheme, ignored = self._module_lookup(prefix)
        from .pinned_embedding import build_pinned_embedding_method, should_use_pinned_embedding

        if self.embed_placement.get(lookup_prefix) == "host_pinned":
            # Declared, so it is served pinned or refused by name here, whatever the layer.
            self._declare_once()
            note_traced_dispatch(prefix, "PinnedHostEmbedding.forward")
            return build_pinned_embedding_method(prefix, layer, declared=True)

        if self._tied_scheme:
            from .tied_vocab import build_tied_method, gather_pair, require_tied_runtime

            model = require_tied_runtime(self._mode)
            if target_scheme.get(VOCAB_OWNER) != self._tied_scheme or prefix == VOCAB_OWNER:
                raise ValueError("unbound tied_vocab: expected a canonical lm_head tie")
            if prefix == "lm_head":
                self._require_a_cutter(prefix)
                self._declare_once()
                method = build_tied_method(dict(self._tied_scheme, source_target=VOCAB_OWNER), layer, model)
                prepare = method.process_weights_after_loading
                grid = self._tied_scheme["grid"]

                def prepare_tied(owner):
                    prepare(owner)
                    native = owner.prepared
                    platform = native.device.type
                    if platform == "cuda":
                        props = torch.cuda.get_device_properties(native.device)
                        platform = getattr(props, "gcnArchName", None) or (props.major, props.minor)
                    table = getattr(getattr(native, "role", None), "table16", None)
                    dtype = (table.dtype if table is not None else
                             torch.bfloat16 if grid == "BF16" else torch.uint8)
                    gather = getattr(native, "gather_pair", None) or gather_pair(grid)
                    note_traced_dispatch(VOCAB_OWNER, *gather, platform, dtype)
                    note_traced_dispatch(prefix, *native.launch_pair, platform, dtype)

                method.process_weights_after_loading = prepare_tied
                return method
        scheme = target_scheme.get(lookup_prefix)
        if scheme is not None:
            scheme = dict(scheme, source_target=self._source_target_for(target_scheme, lookup_prefix))
            scheme.pop("bare_head_alias", None)
        if scheme is not None and scheme.get("structure") == STRUCTURE_EMBEDDING:
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
            from .embedding import build_embedding_method

            if not isinstance(layer, VocabParallelEmbedding) or isinstance(layer, ParallelLMHead):
                raise ValueError(f"{prefix}: embedding_gather requires an input VocabParallelEmbedding")
            self._require_a_cutter(prefix)
            self._declare_once()
            return build_embedding_method(scheme, prefix, layer, self._mode)

        moe_classes = _moe_layer_classes()
        if (moe_classes and isinstance(layer, moe_classes)) or \
                type(layer).__name__ in _moe_class_names() or \
                _looks_like_moe_layer(layer):
            if lookup_prefix in ignored:
                if self._source_passthrough_config is not None:
                    return self._ensure_passthrough_config().get_quant_method(layer, prefix)
                return None
            if scheme is not None and scheme.get("structure") == STRUCTURE_ROUTED_MOE:
                self._declare_once()
                from importlib import import_module

                from .moe_route import ResearchSelectedMoeConfig, build_tessera_moe_method
                from .scheme import MOE_BUILDERS, TESSERA_FP8

                if (self._research_selected_moe is not None
                        and ResearchSelectedMoeConfig.applies_to(scheme)):
                    return _track_dispatch(build_tessera_moe_method(
                        scheme, prefix, self._mode, layer, research_selected=self._research_selected_moe))
                # FAMILY = BUILDER, the way FAMILY = ROUTE holds for a Linear.
                # A family with no builder goes through the FP8 builder's front
                # door, whose first refusal names it (``refuse_a_family_with_no_
                # expert_route``) rather than this branch keeping a second copy
                # of that message.
                module_name, builder_name = MOE_BUILDERS.get(
                    scheme.get("family"), MOE_BUILDERS[TESSERA_FP8])
                builder = getattr(import_module(module_name), builder_name)
                return _track_dispatch(builder(scheme, prefix, self._mode, layer))
            if scheme is not None:
                raise ValueError(
                    f"tessera target {prefix!r}: this is a routed-MoE expert stack but its "
                    f"scheme declares structure "
                    f"{scheme.get('structure', STRUCTURE_DENSE)!r}. A dense scheme names one "
                    "blob per module and the expert route reads one per expert per group; "
                    "serving one through the other would read the wrong tensor rank.")
            raise ValueError(
                f"tessera checkpoint declares no wire for the routed-MoE expert stack "
                f"{prefix!r} and does not ignore it. Returning None here would hand vLLM "
                "UnquantizedFusedMoEMethod -- uninitialised or BF16 expert memory served in "
                "silence -- so the refusal is here. Declare the stack with a routed_moe "
                "scheme, or name it in quantization_config.ignore to pass the experts "
                "through at their source precision.")
        if isinstance(layer, LinearBase):
            if scheme is not None:
                self._require_a_cutter(prefix)
                self._declare_once()
                from .projection_routes import adapt_method

                method = build_tessera_method(scheme, prefix, self._mode)
                return _track_dispatch(adapt_method(method, scheme, prefix, layer))
            if lookup_prefix in ignored:
                if self._source_passthrough_config is not None:
                    return self._ensure_passthrough_config().get_quant_method(layer, prefix)
                return UnquantizedLinearMethod()
            raise ValueError(
                f"tessera checkpoint declares no wire for Linear {prefix!r} and does not ignore "
                "it. Serving it BF16 anyway would make one mistyped target name an artifact that "
                "looks merely disappointing instead of one that refuses: every Linear a Tessera "
                "checkpoint contains is either declared in config_groups or named in "
                "quantization_config.ignore.")
        # The LM head: a route only when the checkpoint DECLARES it (tessera#750
        # WP3, ``head_route``).  An undeclared head -- every checkpoint written
        # before the route -- takes ``None`` below, exactly as before, and vLLM
        # serves it BF16 with ``UnquantizedEmbeddingMethod``.  The input
        # embedding is a ``VocabParallelEmbedding`` but never a
        # ``ParallelLMHead``, so it cannot reach the route.
        head_class = _lm_head_class()
        if head_class is not None and isinstance(layer, head_class):
            if scheme is not None:
                from .head_route import build_tessera_head_method

                self._require_a_cutter(prefix)
                self._declare_once()
                # The exporter names the head by its runtime owner. Its unit
                # retains the source weight name, including a mapped bare head.
                scheme["bare_head_alias"] = (
                    self._body_mapper is not None
                    and self._body_mapper.apply_list(["lm_head.weight"]) == [prefix + ".weight"])
                return _track_dispatch(build_tessera_head_method(scheme, prefix, self._mode, layer))
        # Auto-topology discrete-GPU pinned-host gather for untied passthrough
        # input embeddings (fails closed to stock VRAM on UMA/MPS/unknown;
        # declared STRUCTURE_EMBEDDING always takes precedence above; a declared
        # ``device`` placement keeps the stock embedding).
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

        if isinstance(layer, VocabParallelEmbedding) and not isinstance(layer, ParallelLMHead):
            pinned = should_use_pinned_embedding(self, layer, prefix)
            self._declare_once()
            note_traced_dispatch(prefix, "PinnedHostEmbedding.forward" if pinned else "device_embedding")
            if pinned:
                return build_pinned_embedding_method(prefix, layer)
        # vLLM owns undeclared embeddings, heads and attention.
        return None

    def get_cache_scale(self, name: str):  # pragma: no cover - vLLM optional hook
        return None

    def __repr__(self) -> str:
        return (f"TesseraConfig(modules={len(self.target_scheme)}, ignore={len(self.ignore)}, "
                f"{TESSERA_MODE_ENV}={self._mode!r})")
