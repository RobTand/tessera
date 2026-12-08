"""Replay the runtime's explicit mapper API without depending on vLLM imports."""

from __future__ import annotations

import re


_GLM_MTP_DRAFT_ARCHITECTURE = "Glm5NextMTPModel"
_GLM_LAYER_PREFIX = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_QWEN4_MTP_DRAFT_ARCHITECTURE = "Qwen4ExpMTP"
_QWEN4_MTP_LAYER_PREFIX = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")


def glm5next_mtp_module_prefix(declared: str, *, architecture: str,
                               first_layer: int, count: int) -> str | None:
    """The stock GLM MTP class's extra decoder-block segment, in module space.

    ``Glm5NextMTP.hf_to_vllm_mapper`` strips the checkpoint's
    ``model.language_model.`` prefix to ``model.``. Its separately constructed
    ``Glm5NextMultiTokenPredictorLayer`` then owns ``mtp_block`` below each
    speculative layer. The mapper alone does not distinguish that model class
    from another class with the same prefix rule, so the caller must supply the
    actual draft architecture and layer range from vLLM's own configuration.
    This function changes no checkpoint name or cached-unit identity.
    """
    if architecture != _GLM_MTP_DRAFT_ARCHITECTURE:
        return None
    if (type(first_layer) is not int or type(count) is not int
            or first_layer < 0 or count <= 0):
        return None
    match = _GLM_LAYER_PREFIX.fullmatch(declared)
    if match is None:
        return None
    index = int(match.group(1))
    if not first_layer <= index < first_layer + count:
        return None
    remainder = match.group(2)
    if remainder.startswith("mtp_block."):
        return None
    return f"model.layers.{index}.mtp_block.{remainder}"


def qwen4_mtp_source_prefix(module: str, *, architectures, first_layer, count) -> str | None:
    """The checkpoint name of a Qwen4ExpMTP draft layer's module, or None.

    vLLM ``dae9b505a`` builds draft layer ``i`` at ``mtp.layers.{num_hidden_layers + i}``
    (``models/qwen4_exp/nvidia/mtp.py``), while the checkpoint names it
    ``mtp.layers.{i}``. Its ``_make_draft_vllm_config`` moves the index only for
    ``ignored_layers``, ``exclude_modules`` and ``quantized_layers``, and through
    ``apply_vllm_mapper`` only for quark and compressed-tensors, so a Tessera
    checkpoint's ``ignore`` never sees the shift (tessera#2738). Only the draft
    architecture and the speculative layer range vLLM itself configured qualify;
    every other name returns None. This changes no checkpoint name.
    """
    if (architectures != [_QWEN4_MTP_DRAFT_ARCHITECTURE] or type(first_layer) is not int
            or type(count) is not int or first_layer < 0 or count <= 0):
        return None
    match = _QWEN4_MTP_LAYER_PREFIX.fullmatch(module)
    if match is None:
        return None
    index = int(match.group(1))
    if not first_layer <= index < first_layer + count:
        return None
    return f"mtp.layers.{index - first_layer}.{match.group(2)}"


class PrefixRename:
    """A name-only mapper for one prefix rule a runtime applies in code.

    ``apply_vllm_mapper`` reads only ``apply_list``. This carries a rule a draft
    class applies inside its own ``load_weights`` instead of declaring it as an
    ``hf_to_vllm_mapper`` (the nightly-20260929 ``Glm5NextMTP``: tessera#749),
    so the quant config can see the module names that load writes.
    """

    def __init__(self, old: str, new: str):
        if not old or not old.endswith(".") or (new and not new.endswith(".")):
            raise ValueError(f"a prefix rename maps dotted prefixes, got {old!r} -> {new!r}")
        self.old, self.new = old, new

    def apply_list(self, names):
        return [self.new + name[len(self.old):] if name.startswith(self.old) else name
                for name in names]


def module_name_mapper(mapper):
    """Use the same name-only view the runtime hands quantization configs.

    New runtimes expose get_rename_mapper; earlier wrappers use
    get_unstacked_mapper, and plain tables expose neither. An exception from
    an existing method is a broken mapper and propagates rather than falling
    back to a different translation.
    """
    for name in ("get_rename_mapper", "get_unstacked_mapper"):
        unwrap = getattr(mapper, name, None)
        if unwrap is not None:
            return unwrap()
    return mapper
