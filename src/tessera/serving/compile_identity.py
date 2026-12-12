"""Include the selected forward in vLLM's compile-cache key.

vLLM checks the files that the cached forward traced. Two loads of the same
files can select different operators, decoders, operand types or embedding
storage. The cached forward can then use a missing attribute or run the
wrong kernel.

Declare the version and mode in additional_config at construction. Keep the
record because vLLM can leave its config context before weight preparation.
Preparation records the actual choices before the first worker cache lookup.
"""
from __future__ import annotations

import collections
import hashlib
import json
from importlib import import_module
from typing import Any

from .. import __version__

__all__ = ["TESSERA_KEY", "DISPATCH_FACT", "declare_compile_identity",
           "declare_compile_identity_in", "declared_forward_is_compiled",
           "note_traced_dispatch", "traced_dispatch", "reset_for_tests"]

TESSERA_KEY = "tessera"

#: The fact ``note_traced_dispatch`` maintains: a histogram of the ops the
#: traced modules dispatch through plus a digest of the per-module pairs.
#: Named rather than spelt inline because the tests read it.
DISPATCH_FACT = "traced_dispatch"

#: The record and compile mode declared during model construction, and the
#: per-module dispatch accumulated at load. Process-global: one process serves
#: one model. A different record starts a fresh dispatch accumulation.
_STATE: dict[str, Any] = {"record": None, "dispatch": {}, "compiled": False}


def _forward_is_compiled(config: Any) -> bool:
    """True unless vLLM's compilation mode is NONE (``--enforce-eager``)."""
    compilation = getattr(config, "compilation_config", None)
    mode = getattr(compilation, "mode", None)
    name = getattr(mode, "name", None)
    return name is not None and name != "NONE"


def declare_compile_identity_in(config: Any, **facts: Any) -> dict | None:
    """Record ``facts`` under ``config.additional_config["tessera"]``.

    Returns the record.  Returns None, declaring nothing, when the config's
    ``additional_config`` is not a dict and the forward is not compiled (there
    is no cache key to protect).  Refuses a non-dict ``additional_config``
    under a compiled forward, and a fact that contradicts one declared earlier
    for the same config.
    """
    compiled = _forward_is_compiled(config)
    # The construction context need not still be current during weight load.
    _STATE["compiled"] = compiled
    extra = getattr(config, "additional_config", None)
    if not isinstance(extra, dict):
        if compiled:
            raise RuntimeError(
                f"cannot fold the Tessera serving identity {facts!r} into vLLM's "
                f"compile-cache key: additional_config is a {type(extra).__name__}, not "
                "a dict, and the forward is compiled, so different serving configurations could share "
                "one cached forward; serve with --enforce-eager or pass a dict "
                "--additional-config")
        _STATE.update(record=None, dispatch={})
        return None
    record = extra.setdefault(TESSERA_KEY, {})
    if not isinstance(record, dict):
        raise RuntimeError(
            f"additional_config[{TESSERA_KEY!r}] is a {type(record).__name__}, not a "
            "dict; the Tessera plugin owns that key for its compile-cache identity")
    if facts.get("version", __version__) != __version__:
        raise RuntimeError(f"Tessera compile identity version must be {__version__!r}")
    facts["version"] = __version__
    for key, value in facts.items():
        prior = record.get(key)
        if key in record and prior != value:
            raise RuntimeError(
                f"Tessera compile identity {key}={value!r} contradicts the declared {key}={prior!r}")
        record[key] = value
    # Remember the record the late per-module facts are written into, and start
    # a fresh accumulation when it is a different record: one process serves one
    # model, so a second record is a test, not a second lane of one serve.
    if _STATE["record"] is not record:
        _STATE["record"] = record
        _STATE["dispatch"] = {}
    elif _STATE["dispatch"]:
        record[DISPATCH_FACT] = _render_dispatch(_STATE["dispatch"])
    return record


def _render_dispatch(dispatch: dict) -> str:
    """Show the operator counts and hash all dispatch facts in module order."""
    pairs = json.dumps(dispatch, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(pairs.encode()).hexdigest()[:16]
    counts = collections.Counter(value[0] for value in dispatch.values())
    histogram = "+".join(f"{op}={n}" for op, n in sorted(counts.items()))
    return f"{histogram}#{digest}"


def note_traced_dispatch(prefix: str, op: str, decoder="", platform="", operand_dtype="") -> str | None:
    """Record the resolved operation for one module before vLLM hashes the model."""
    record = _STATE["record"]
    if record is None:
        return None
    _STATE["dispatch"][str(prefix)] = (str(op), decoder, platform, str(operand_dtype))
    value = _render_dispatch(_STATE["dispatch"])
    record[DISPATCH_FACT] = value
    return value


def traced_dispatch() -> dict:
    """The per-module dispatch accumulated so far (a copy), for tests."""
    return {name: value[0] for name, value in _STATE["dispatch"].items()}


def reset_for_tests() -> None:
    """Forget the remembered record, compile mode and dispatch.

    Only tests need this: a serve builds one model in one process.  Named the
    way ``ext.reset_for_tests`` is, for the same reason.
    """
    _STATE["record"] = None
    _STATE["dispatch"] = {}
    _STATE["compiled"] = False


def _current_vllm_config():
    """vLLM's current config, or None when vLLM is absent or none is current."""
    try:
        vllm_config_module = import_module("vllm.config")
    except ImportError:
        return None
    getter = getattr(vllm_config_module, "get_current_vllm_config_or_none", None)
    if getter is not None:
        return getter()
    try:  # older vLLM: the getter asserts when nothing is current
        return vllm_config_module.get_current_vllm_config()
    except (AttributeError, AssertionError):
        return None


def declared_forward_is_compiled() -> bool:
    """The compile mode saved at declaration, without a late config lookup.

    False before any declaration (a bare method has no declared compiled
    forward). Weight loading reads the construction-time fact even after
    vLLM has left its current-config context.
    """
    return _STATE["compiled"]


def declare_compile_identity(**facts: Any) -> dict | None:
    """``declare_compile_identity_in`` on vLLM's current config.

    None when vLLM is absent or no config is current (methods built bare in
    tests): there is no compile cache to key.
    """
    config = _current_vllm_config()
    if config is None:
        return None
    return declare_compile_identity_in(config, **facts)
