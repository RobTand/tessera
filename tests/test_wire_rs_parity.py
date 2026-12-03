"""``tessera._wire_rs``: fail-closed configuration, and parity with the Python reference.

Every test here runs whether or not ``TESSERA_WIRE_RS_LIB`` is set.  The
configuration tests need no library.  The parity tests compare the engine the
environment selects against the Python reference and count what the engine
served: with no library that count is 0, and with one it equals every case in
the engine's domain, so a library that quietly refused would fail here rather
than compare Python with Python.
"""

import hashlib
import os
import random
import types

import pytest

from tessera import _wire_rs, scale_codec
from tessera.calculator import terminal_rate
from tessera.trellis import body_bits

LIB = os.environ.get("TESSERA_WIRE_RS_LIB")
_PIN = "0" * 64


@pytest.fixture
def fresh(monkeypatch):
    """A process that has made no wire call yet, with no engine configured."""
    monkeypatch.setattr(_wire_rs, "_SEEN", None)
    monkeypatch.setattr(_wire_rs, "_LOADED", {})
    for name in _wire_rs._ENV:
        monkeypatch.delenv(name, raising=False)

    def configure(mode=None, lib=None, pin=None):
        for name, value in zip(_wire_rs._ENV, (mode, lib, pin)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)

    return configure


@pytest.fixture
def served(monkeypatch):
    """Count the engine calls that returned OK."""
    count = {"ok": 0}
    real = _wire_rs._call

    def counting(*args):
        ok = real(*args)
        count["ok"] += ok
        return ok

    monkeypatch.setattr(_wire_rs, "_call", counting)
    return count


# -- configuration: checked before any input, and fail closed ----------------

#: Inputs the engine would never serve: the configuration must still be read first.
_INELIGIBLE = (
    lambda: _wire_rs.scale_classes(0.5),
    lambda: _wire_rs.body_bits_sum((True,), 8, 1),
)


@pytest.mark.parametrize("call", _INELIGIBLE)
@pytest.mark.parametrize(
    "mode, lib, pin, message",
    [
        ("fast", None, None, "is not one of"),
        ("", None, None, "is not one of"),
        ("rust", None, None, "TESSERA_WIRE_RS_LIB is unset"),
        (None, "/nonexistent/lib.so", None, "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "", "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "A" * 64, "64 lowercase hex"),
        (None, "/nonexistent/lib.so", "0" * 63, "64 lowercase hex"),
        (None, None, _PIN, "names no library"),
        (None, "", _PIN, "names no library"),
        ("python", "/nonexistent/lib.so", "zz", "64 lowercase hex"),
        (None, "libtessera_wire_rs.so", _PIN, "not an absolute path"),
        (None, "/nonexistent/lib.so", _PIN, "cannot open"),
    ],
)
def test_bad_configuration_raises_before_eligibility(fresh, call, mode, lib, pin, message):
    fresh(mode, lib, pin)
    with pytest.raises(_wire_rs.WireEngineError, match=message):
        call()


def test_unset_and_python_mode_serve_nothing(fresh):
    assert _wire_rs.engine() is None
    assert _wire_rs.scale_classes(0) is None
    assert _wire_rs.body_bits_sum((1, 2), 8, 1) is None
    fresh("python", "/nonexistent/lib.so", _PIN)
    _wire_rs._SEEN = None
    assert _wire_rs.engine() is None


def test_configuration_change_between_calls_fails_closed(fresh):
    assert _wire_rs.engine() is None
    fresh("python")
    with pytest.raises(_wire_rs.WireEngineError, match="changed after the first wire call"):
        _wire_rs.scale_classes(0)


def _pin_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def test_symlink_fifo_directory_and_wrong_pin_are_refused(fresh, tmp_path):
    real = tmp_path / "lib.so"
    real.write_bytes(b"\x7fELF not really a library")
    link = tmp_path / "link.so"
    link.symlink_to(real)
    fifo = tmp_path / "fifo.so"
    os.mkfifo(fifo)
    cases = [
        (str(link), _pin_of(real), "cannot open without following links"),
        (str(fifo), _PIN, "not a regular file"),
        (str(tmp_path), _PIN, "not a regular file"),
        (str(real), _PIN, "not the pinned"),
        (str(real), _pin_of(real), "verified bytes do not load"),
    ]
    for path, pin, message in cases:
        with pytest.raises(_wire_rs.WireEngineError, match=message):
            _wire_rs.load(path, pin)


def test_an_engine_defect_status_raises():
    for status in (2, 3, -1, 99):
        lib = types.SimpleNamespace(twr_x=lambda *args, status=status: status)
        with pytest.raises(_wire_rs.WireEngineError, match=f"returned status {status}"):
            _wire_rs._call(lib, "twr_x")
    assert _wire_rs._call(types.SimpleNamespace(twr_x=lambda: 1), "twr_x") is False


# -- parity: the engine the environment selects against the reference --------


def _reference_ordinals(clip):
    return bytes(
        scale_codec._ORDINALS[scale_codec.classify_group(base, refinement, clip)]
        for base in range(256)
        for refinement in range(256)
    )


@pytest.mark.parametrize("clip", [-300, -9, 0, 1, 300])
def test_scale_census_matches_the_reference(served, clip):
    reference = _reference_ordinals(clip)
    assert _wire_rs.scale_classes(clip) == (reference if LIB else None)
    assert scale_codec.legal_set_digest(clip) == hashlib.sha256(reference).hexdigest()
    census = {}
    for ordinal in reference:
        key = scale_codec._CLASSES[ordinal].value
        census[key] = census.get(key, 0) + 1
    served_census = scale_codec.classification_census(clip)
    assert list(served_census.items()) == list(census.items())
    assert served["ok"] == (3 if LIB else 0)


def test_scale_census_out_of_domain_falls_back_to_the_reference(served):
    for clip in (1 << 31, -(1 << 31) - 1, True, 0.5, 10**4300):
        assert _wire_rs.scale_classes(clip) is None
    with pytest.raises(TypeError, match="clip exponent must be an exact integer"):
        scale_codec.classification_census(0.5)
    assert scale_codec.legal_set_digest(True) == scale_codec.legal_set_digest(1)
    assert served["ok"] == (1 if LIB else 0)


def _reference_sum(rates, steps, span):
    try:
        return sum(body_bits(rate, steps, span) for rate in rates)
    except Exception as exc:  # noqa: BLE001 -- the outcome is what is compared
        return type(exc)


def _in_domain(rates, steps, span):
    """Whether the engine must serve this case: exact ints, and every partial result in range."""
    words = range(-(1 << 63), 1 << 63)
    if type(rates) not in (tuple, list) or any(type(r) is not int or r not in words for r in rates):
        return False
    if type(steps) is not int or type(span) is not int or steps not in words or span not in words:
        return False
    if not rates:
        return True
    if span < 1 or steps % span:
        return False
    wide, total = range(-(1 << 127), 1 << 127), 0
    for rate in rates:
        term = span * rate
        if term not in wide or term + span - 1 not in wide or (term + span - 1) * (steps // span) not in wide:
            return False
        total += (term + span - 1) * (steps // span)
        if total not in wide:
            return False
    return total in words


def _fuzz_cases(count, seed=2255):
    rng = random.Random(seed)
    edges = [0, 1, 2, 3, -1, -(1 << 63), (1 << 63) - 1, 1 << 63, 1 << 64, 10**4300, True, False]
    for _ in range(count):
        shape = rng.random()
        if shape < 0.6:
            rates = tuple(rng.choice((1, 2, 3)) for _ in range(rng.randrange(0, 600)))
        elif shape < 0.8:
            rates = tuple(rng.randrange(-(1 << 40), 1 << 40) for _ in range(rng.randrange(0, 40)))
        else:
            rates = tuple(rng.choice(edges + [rng.randrange(-9, 9)]) for _ in range(rng.randrange(0, 6)))
        if rng.random() < 0.1:
            rates = list(rates)
        span = rng.choice((1, 1, 2, 3, 4, 0, -1, rng.choice(edges)))
        steps = rng.choice((rng.randrange(0, 1 << 14), rng.randrange(-64, 64), rng.choice(edges)))
        if type(span) is int and span >= 1 and type(steps) is int and rng.random() < 0.7:
            steps -= steps % span
        yield rates, steps, span


def test_body_bits_sum_differential_fuzz(served):
    in_domain = 0
    for rates, steps, span in _fuzz_cases(4000):
        reference = _reference_sum(rates, steps, span)
        native = _wire_rs.body_bits_sum(rates, steps, span)
        if _in_domain(rates, steps, span):
            in_domain += 1
            assert native == (reference if LIB else None), (rates[:8], steps, span)
        else:
            assert native is None, (rates[:8], steps, span)
    assert in_domain > 1500
    assert served["ok"] == (in_domain if LIB else 0)


@pytest.mark.parametrize(
    "q256, rows, columns, shape",
    [
        (512, 4096, 4096, {}),
        (512, 4096, 16384, dict(superblock_columns=256)),
        (1024, 1024, 1024, dict(with_scale_refine=True, cap=7, completion=3)),
        (512, 64, 64, dict(arity=2, span=2)),
        (512, 8, 0, {}),
    ],
)
def test_layout_pricing_matches_the_reference(served, monkeypatch, q256, rows, columns, shape):
    def price():
        try:
            return terminal_rate(q256, rows, columns, **shape)
        except Exception as exc:  # noqa: BLE001 -- the outcome is what is compared
            return type(exc), str(exc)

    selected = price()
    calls = served["ok"]
    with monkeypatch.context() as patch:
        patch.setattr(_wire_rs, "engine", lambda: None)
        assert price() == selected
    if columns:
        assert not isinstance(selected, tuple), selected
        assert (calls > 0) == bool(LIB)
