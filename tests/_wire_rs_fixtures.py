"""Fixtures the tessera-wire-rs test files share: whether an engine is loaded, and the
engine calls one test served."""

import atexit
import collections
import os

import pytest

from tessera import native_wire

#: Every engine call that returned OK in this process, by C symbol.
SERVED = collections.Counter()

if os.environ.get("TESSERA_RUST_ENGINES"):
    # The Bazel lane (tools/bazel/runtime.py) builds the library from this crate and requires
    # it. Load that build now with the real loader, as the engine this process decided on: a
    # missing or broken library raises here instead of comparing Python with itself. PINNED
    # stays the published pin, so the serving contract still validates.
    native_wire._CACHE = (tuple(map(os.environ.get, native_wire._ENV)), native_wire.load(
        os.environ["TESSERA_WIRE_RS_BUILT"], os.environ["TESSERA_WIRE_RS_BUILT_SHA256"]))
    atexit.register(lambda: SERVED and print("tessera-wire-rs served:", dict(SERVED)))


def loaded() -> bool:
    """Whether the configuration (or this machine's pin) loads an engine; the Bazel lane must have one."""
    engine = native_wire.engine()
    if engine is None and os.environ.get("TESSERA_RUST_ENGINES"):
        raise RuntimeError("the Bazel lane requires the engine, and native_wire.engine() gives none")
    return engine is not None


@pytest.fixture
def enabled() -> bool:
    """Whether this test runs against a loaded engine."""
    return loaded()


def calls(**names: int) -> "collections.Counter":
    """The engine calls a test expects served, by C symbol: none when no engine is loaded."""
    return collections.Counter({"ok": sum(names.values()), **names} if loaded() else {})


@pytest.fixture
def served(monkeypatch):
    """The engine calls that returned OK: ``"ok"`` in all, and each C symbol's own count."""
    count = collections.Counter()
    real = native_wire._call

    def counting(lib, name, *args):
        served = real(lib, name, *args)
        count.update({"ok": served, name: served})
        SERVED.update({name: served})
        return served

    monkeypatch.setattr(native_wire, "_call", counting)
    return count
