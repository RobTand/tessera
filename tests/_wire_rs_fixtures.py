"""Fixtures the tessera-wire-rs test files share: whether an engine is loaded, and the
engine calls one test served."""

import collections

import pytest

from tessera import native_wire


def loaded() -> bool:
    """Whether the configuration (or this machine's pin) loads an engine."""
    return native_wire.engine() is not None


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
        return served

    monkeypatch.setattr(native_wire, "_call", counting)
    return count
