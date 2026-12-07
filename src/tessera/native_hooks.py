"""The registration hooks through which an opt-in native engine serves a Python op.

A module whose op a native engine can serve reads its hook here, and calls the
engine only when one is registered.  It never imports the engine: ``tessera.serving``
reaches these modules, and nothing it reaches may load a library its runtime
contract does not declare (``tests/test_serving_native_extensions.py``).
``tessera._wire_rs.enable()`` registers its engines.

An engine returns ``None`` for any input outside the domain it reproduces
exactly, and the Python reference then runs: the reference is the fallback,
the differential oracle and the one home of every refusal message.
"""

from __future__ import annotations

#: Each hook's engine, ``None`` until one is registered.
_ENGINES: "dict[str, object]" = dict.fromkeys(("scale_census", "unpack_body", "pack_body", "window_codes"))


def register(name: str, engine) -> None:
    """Route the op ``name`` through ``engine``; ``None`` restores the Python reference."""
    if name not in _ENGINES:
        raise KeyError(f"no native hook is named {name!r}; the hooks are {sorted(_ENGINES)}")
    if engine is not None and not callable(engine):
        raise TypeError(f"a native engine is a callable or None, not {type(engine).__name__}: {engine!r}")
    _ENGINES[name] = engine


def engine(name: str):
    """The engine registered for ``name``, or ``None``."""
    return _ENGINES[name]
