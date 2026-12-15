"""Count real Rust calls by ABI symbol."""

import atexit
import collections
import os

import pytest

from tessera import native_wire

#: Every engine call that returned OK in this process, by C symbol.
SERVED = collections.Counter()

if os.environ.get("TESSERA_RUST_ENGINES"):
    atexit.register(lambda: SERVED and print("tessera-wire-rs served:", dict(SERVED)))


def calls(**names: int) -> "collections.Counter":
    return collections.Counter({"ok": sum(names.values()), **names})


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
