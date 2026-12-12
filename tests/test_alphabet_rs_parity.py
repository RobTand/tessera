"""The Rust engine reproduces ``tessera.alphabet``'s Python reference bit for bit (#2238).

Each case runs a public function twice: once with the engine that
``TESSERA_ALPHABET_RS`` (pinned by ``TESSERA_ALPHABET_RS_SHA256``) names
installed in ``alphabet``, and once with no engine, so that the Python
reference runs.  The results are compared by type and bit
pattern, so ``-0.0`` against ``0.0`` or a tuple against a list is a failure.
Each case also asserts that the engine ran and accepted every call it got:
a refusal would compare the reference with itself.

The rosters are derived, not listed: the grids are the registered wire grids
that have a forest body, and the rates are every rung each one admits.
"""

from dataclasses import replace
import os
import random
import struct

import pytest

from tessera import _alphabet_rs, alphabet
from tessera.alphabet import (
    E2M1_GRID, GAUSSIAN_SOURCE, GROUP_SCALED_SOURCE, SERIALISABLE_GRIDS, AnchorForest, PayloadGrid,
    build_forest, grid_digest, lloyd_max_grid, tuple_grid,
)
from tessera.errors import GrammarError

#: The Bazel lane (TESSERA_RUST_ENGINES, tools/bazel/runtime.py) requires the engine: there a load
#: with no library raises, by variable, and nothing skips.
ENGINE = (_alphabet_rs.load() if os.environ.get(_alphabet_rs.PATH_ENV) or os.environ.get("TESSERA_RUST_ENGINES")
          else None)

pytestmark = pytest.mark.skipif(
    ENGINE is None,
    reason="TESSERA_ALPHABET_RS names no cdylib: the Rust engine is not loaded, so there is nothing to compare",
)


def _forest_grids():
    grids = []
    for grid in SERIALISABLE_GRIDS.values():
        try:
            alphabet.require_forest_grid(grid)
        except GrammarError:
            continue
        grids.append(grid)
    return grids


def _entry(grid, rate):
    """The engine call ``build_forest`` makes last for this rung."""
    if rate == grid.rate_cap:
        return "tas_group_scaled_source"
    return "tas_scalar_blocks" if grid.arity == 1 else "tas_kd_blocks"


FOREST_RUNGS = [(grid, rate) for grid in _forest_grids() for rate in range(1, grid.rate_cap + 1)]


class _Spy:
    """The loaded library, with every call's entry point and status recorded."""

    def __init__(self, lib):
        self.lib, self.calls = lib, []

    def __getattr__(self, name):
        function = getattr(self.lib, name)

        def call(*args):
            status = function(*args)
            self.calls.append((name, status))
            return status

        return call


def _canonical(value):
    if isinstance(value, AnchorForest):
        return ("forest", value.rate, value.blocks, grid_digest(value.grid))
    if isinstance(value, PayloadGrid):
        return ("grid", _canonical(value.values), value.native, value.keys, value.name, value.arity)
    if type(value) is float:
        return struct.pack("<d", value)
    if type(value) in (tuple, list):
        return (type(value).__name__, tuple(_canonical(item) for item in value))
    return value


def _both(monkeypatch, run, entry):
    """``run()`` on the engine and on the reference, after proving the engine took it."""
    spy = _Spy(ENGINE.lib)
    monkeypatch.setattr(ENGINE, "lib", spy)
    monkeypatch.setattr(alphabet, "_ENGINE", ENGINE)
    fast = run()
    assert entry in {name for name, _ in spy.calls}, f"{entry} never reached the engine: {spy.calls}"
    assert all(status == 0 for _, status in spy.calls), f"the engine refused: {spy.calls}"
    monkeypatch.setattr(alphabet, "_ENGINE", None)
    slow = run()
    monkeypatch.setattr(ENGINE, "lib", spy.lib)
    assert _canonical(fast) == _canonical(slow)
    return fast


@pytest.mark.parametrize("count,sigma", [
    (0, 1.0), (1, 1.0), (2, -2.5), (7, 0.37), (1000, 448.0), (1 << 12, 1.0), (1 << 14, 1.0),
    (17, 0.0), (17, -0.0), (1 << 14, 1.7),
])
def test_gaussian_source(monkeypatch, count, sigma):
    _both(monkeypatch, lambda: GAUSSIAN_SOURCE(count, sigma), "tas_gaussian_source")


@pytest.mark.parametrize("peak,group,count", [
    (6.0, 16, 1 << 14), (448.0, 16, 1 << 14), (1.0, 7, 1000), (3.5, 32, 4096), (6.0, 16, 10), (6.0, 1, 64),
])
def test_group_scaled_source(monkeypatch, peak, group, count):
    _both(monkeypatch, lambda: GROUP_SCALED_SOURCE(peak, group, count), "tas_group_scaled_source")


def _sources(seed):
    rng = random.Random(seed)
    gauss = sorted(rng.gauss(0.0, rng.choice((0.3, 1.0, 5.0))) for _ in range(rng.randrange(1, 3000)))
    return {
        "gauss": gauss,
        "unsorted": [rng.uniform(-6.0, 6.0) for _ in range(rng.randrange(1, 2000))],
        "ties": sorted(round(rng.gauss(0.0, 2.0), 1) for _ in range(rng.randrange(1, 2000))),
        "laplace": tuple(sorted(rng.expovariate(1.0) * rng.choice((-1.0, 1.0)) for _ in range(1500))),
    }


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("size", [2, 3, 16, 64])
def test_lloyd_levels(monkeypatch, seed, size):
    for source in _sources(seed).values():
        for iterations in (1000, 0, 5):
            _both(monkeypatch, lambda: alphabet._lloyd_levels(source, size, iterations), "tas_lloyd_levels")


@pytest.mark.parametrize("size,sigma,samples", [(16, 1.0, 1 << 12), (8, 2.0, 1 << 11), (64, 0.5, 1 << 12)])
def test_lloyd_max_grid(monkeypatch, size, sigma, samples):
    _both(monkeypatch, lambda: lloyd_max_grid(size, sigma, samples=samples), "tas_lloyd_levels")


@pytest.mark.parametrize("grid,rate", FOREST_RUNGS, ids=lambda v: v.name if isinstance(v, PayloadGrid) else str(v))
def test_build_forest_every_registered_rung(monkeypatch, grid, rate):
    """The default source, every rung of every registered grid that has a forest body."""
    _both(monkeypatch, lambda: build_forest(rate, grid=grid), _entry(grid, rate))


@pytest.mark.parametrize("sigma", [0.5, 2.0])
@pytest.mark.parametrize("grid", _forest_grids(), ids=lambda g: g.name)
def test_build_forest_linear_encoding_call_shape(monkeypatch, grid, sigma):
    """``linear_encoding._build_plan``'s call: an explicit Gaussian source at a column sigma."""
    samples = GAUSSIAN_SOURCE(1 << 14, sigma)
    for rate in (1, grid.rate_cap // 2, grid.rate_cap - 1):
        _both(monkeypatch, lambda: build_forest(rate, samples=samples, grid=grid), _entry(grid, rate))


@pytest.mark.parametrize("seed", range(40))
def test_build_forest_randomized(monkeypatch, seed):
    """Random grids, rates and sources, including unsorted, tied and tiny ones."""
    rng = random.Random(1000 + seed)
    levels = rng.choice((16, 32))
    grid = rng.choice((E2M1_GRID, alphabet.E4M3_GRID, lloyd_max_grid(levels, rng.uniform(0.5, 3.0), samples=1 << 10)))
    rate = rng.randrange(1, grid.rate_cap)
    samples = rng.choice(list(_sources(seed).values()))
    samples = type(samples)(value * rng.uniform(0.5, 4.0) for value in samples)
    _both(monkeypatch, lambda: build_forest(rate, samples=samples, grid=grid), "tas_scalar_blocks")


@pytest.mark.parametrize("partition", ["coset", "stride"])
def test_build_forest_ktuple_every_sub_cap_rung(monkeypatch, partition):
    grid = tuple_grid(E2M1_GRID, 2, partition)
    for rate in range(1, grid.rate_cap):
        _both(monkeypatch, lambda: build_forest(rate, grid=grid), "tas_kd_blocks")


@pytest.mark.parametrize("rate", [2, 6, 10])
def test_build_forest_arity_three(monkeypatch, rate):
    grid = tuple_grid(E2M1_GRID, 3)
    _both(monkeypatch, lambda: build_forest(rate, grid=grid), "tas_kd_blocks")


@pytest.mark.parametrize("digest,grid", list(SERIALISABLE_GRIDS.items()), ids=lambda v: getattr(v, "name", str(v)[:8]))
def test_grid_digest_reproduces_every_registered_digest(monkeypatch, digest, grid):
    """A fresh copy is not in the digest cache, so the engine hashes the whole payload."""
    copy = replace(grid, values=list(grid.values))
    assert _both(monkeypatch, lambda: grid_digest(copy), "tas_grid_digest") == digest


@pytest.mark.parametrize("grid", [
    replace(E2M1_GRID, name="other", native=None),
    replace(E2M1_GRID, values=(-0.0,) + E2M1_GRID.values[1:]),
    PayloadGrid("ints", tuple(range(16))),
], ids=["no-native", "negative-zero", "int-values"])
def test_grid_digest_variants(monkeypatch, grid):
    _both(monkeypatch, lambda: grid_digest(grid), "tas_grid_digest")


@pytest.mark.parametrize("samples", [(0, 1, 2.5, -1.0), (0.5, float("nan"), 1.0), ()])
def test_refused_inputs_still_return_the_reference(monkeypatch, samples):
    """An int, a NaN or an empty source runs the reference, whatever it returns or raises."""
    def run():
        try:
            return build_forest(2, samples=samples)
        except Exception as error:  # noqa: BLE001 -- the reference's own refusal is the result
            return (type(error).__name__, str(error))

    spy = _Spy(ENGINE.lib)
    monkeypatch.setattr(ENGINE, "lib", spy)
    monkeypatch.setattr(alphabet, "_ENGINE", ENGINE)
    fast = run()
    assert ("tas_scalar_blocks", 0) not in spy.calls
    monkeypatch.setattr(alphabet, "_ENGINE", None)
    assert _canonical(fast) == _canonical(run())


@pytest.mark.parametrize("entry,run", [
    ("tas_group_scaled_source", lambda: GROUP_SCALED_SOURCE(1.0, 2**64 + 1, 4)),
    ("tas_lloyd_levels", lambda: alphabet._lloyd_levels((0.0, 2.0, 3.0), 2, 2**64)),
    ("tas_lloyd_levels", lambda: alphabet._lloyd_levels((0.0, 2.0, 3.0), 2, True)),
    ("tas_gaussian_source", lambda: GAUSSIAN_SOURCE(True, 1.0)),
    ("tas_gaussian_source", lambda: GAUSSIAN_SOURCE(3, 1)),
], ids=["group-past-size_t", "iterations-past-size_t", "bool-iterations", "bool-count", "int-sigma"])
def test_an_integer_the_abi_cannot_carry_is_declined(monkeypatch, entry, run):
    """An argument past its C type, or not an exact ``int``/``float``, never wraps at ctypes: the reference runs."""
    spy = _Spy(ENGINE.lib)
    monkeypatch.setattr(ENGINE, "lib", spy)
    monkeypatch.setattr(alphabet, "_ENGINE", ENGINE)
    fast = run()
    assert entry not in {name for name, _ in spy.calls}, f"{entry} reached the engine: {spy.calls}"
    monkeypatch.setattr(alphabet, "_ENGINE", None)
    assert _canonical(fast) == _canonical(run())


def test_a_depth_past_uint32_is_declined_before_the_call(monkeypatch):
    spy = _Spy(ENGINE.lib)
    monkeypatch.setattr(ENGINE, "lib", spy)
    values = tuple(float(v) for v in range(16))
    assert ENGINE.scalar_blocks(values, tuple(range(16)), (0.5,), 8, 2, 2**32 + 1) is None
    assert ENGINE.kd_blocks(values, 1, tuple((v,) for v in range(16)), 8, 2, 2**32 + 1) is None
    assert spy.calls == []


class _KeyList(list):
    """A list subclass: its iteration could differ from what the engine would be handed."""


class _FalsyTuple(tuple):
    """A tuple subclass that is falsy however many items it holds."""

    def __bool__(self):
        return False


def test_a_container_subclass_is_declined_before_any_truth_test(monkeypatch):
    """Exact ``tuple``/``list`` containers only, checked on the supplied object and not on ``x or ()``."""
    spy = _Spy(ENGINE.lib)
    monkeypatch.setattr(ENGINE, "lib", spy)
    grid = tuple_grid(E2M1_GRID, 2)
    keys = _KeyList(grid.keys)
    assert ENGINE.kd_blocks(grid.values, grid.arity, keys, 16, 16, 4) is None
    assert ENGINE.kd_blocks(grid.values, grid.arity, tuple(_KeyList(k) for k in grid.keys), 16, 16, 4) is None
    native = _FalsyTuple(E2M1_GRID.native)
    assert ENGINE.grid_digest(b"tessera-grid-v1|", E2M1_GRID.values, native, E2M1_GRID.keys) is None
    assert ENGINE.grid_digest(b"tessera-grid-v1|", E2M1_GRID.values, E2M1_GRID.native, _KeyList(E2M1_GRID.keys)) is None
    assert ENGINE.scalar_blocks(E2M1_GRID.values, _KeyList(range(16)), (0.5,), 8, 2, 1) is None
    assert spy.calls == [], f"a subclass container reached the engine: {spy.calls}"


def test_a_falsy_native_subclass_digests_as_the_reference_does(monkeypatch):
    grid = replace(E2M1_GRID, name="falsy-native", native=_FalsyTuple(E2M1_GRID.native))
    spy = _Spy(ENGINE.lib)
    monkeypatch.setattr(ENGINE, "lib", spy)
    monkeypatch.setattr(alphabet, "_ENGINE", ENGINE)
    fast = grid_digest(grid)
    assert "tas_grid_digest" not in {name for name, _ in spy.calls}
    monkeypatch.setattr(alphabet, "_ENGINE", None)
    assert fast == grid_digest(grid)
