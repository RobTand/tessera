"""GLM-5-Next model detection and the install cache shared by its overrides."""
from __future__ import annotations

from typing import Any, Callable
import weakref

GLM5NEXT_ARCHITECTURES = frozenset({"Glm5NextForConditionalGeneration", "Glm5NextForCausalLM"})


def is_glm5next(config: Any) -> bool:
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    archs = set(getattr(hf, "architectures", None) or ())
    return bool(archs & GLM5NEXT_ARCHITECTURES)


def cached_install(cache: dict, key: Any, config: Any, install: Callable[..., bool], *args: Any) -> bool:
    """Reuse the install decision while the same config owns this key."""
    entry = cache.get(key)
    if entry is not None and entry[0]() is config:
        return entry[1]

    def discard(ref):
        current = cache.get(key)
        if current is not None and current[0] is ref:
            del cache[key]

    try:
        owner = weakref.ref(config, discard)
    except TypeError:
        # Some configs cannot take a weak reference. Hold them until the cache clears.
        owner = lambda: config
    active = install(config, *args)
    cache[key] = owner, active
    return active
