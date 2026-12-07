"""Fixtures the tessera-wire-rs test files share: the configured library, and
the engine registered and counted for one test."""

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


@pytest.fixture
def served(monkeypatch):
    """Count the engine calls that returned OK."""
    count = {"ok": 0}
    real = _wire_rs._call

    def counting(*args):
        served = real(*args)
        count["ok"] += served
        return served

    monkeypatch.setattr(_wire_rs, "_call", counting)
    return count
