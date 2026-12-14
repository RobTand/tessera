"""Replay the runtime's explicit mapper API without depending on vLLM imports."""

from __future__ import annotations

from ..source_descriptor import rewrite_draft


def glm5next_mtp_module_prefix(declared: str, *, architecture: str,
                               first_layer: int, count: int) -> str | None:
    """Insert the draft block below a mapped decoder layer."""
    return rewrite_draft(declared, [architecture], first_layer, count, relative=False)


def qwen4_mtp_source_prefix(module: str, *, architectures, first_layer, count) -> str | None:
    """Map an absolute runtime layer index to its checkpoint index."""
    return rewrite_draft(module, architectures, first_layer, count, relative=True)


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
