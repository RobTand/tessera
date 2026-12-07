"""Fixtures the tessera-wire-rs test files share: the configured library, and
the engine registered and counted for one test."""

import collections
import os

import pytest

from tessera import _wire_rs, native_hooks

LIB = os.environ.get("TESSERA_WIRE_RS_LIB")


@pytest.fixture
def enabled(monkeypatch):
    """The engine the environment selects, registered for this test only."""
    for name in native_hooks._ENGINES:
        monkeypatch.setitem(native_hooks._ENGINES, name, None)
    assert _wire_rs.enable() is bool(LIB)
    assert (native_hooks.engine("scale_census") is _wire_rs.scale_classes) is bool(LIB)


def calls(**names: int) -> "collections.Counter":
    """The engine calls a test expects served, by C symbol: none when no library is set."""
    return collections.Counter({"ok": sum(names.values()), **names} if LIB else {})


@pytest.fixture
def served(monkeypatch):
    """The engine calls that returned OK: ``"ok"`` in all, and each C symbol's own count."""
    count = collections.Counter()
    real = _wire_rs._call

    def counting(lib, name, *args):
        served = real(lib, name, *args)
        count.update({"ok": served, name: served})
        return served

    monkeypatch.setattr(_wire_rs, "_call", counting)
    return count
