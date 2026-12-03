"""``tessera.alphabet``'s engine slot: validated, and scoped per thread (#2238).

No library is needed: a stand-in engine answers every call with a value that
names it, so each assertion reads which engine a call reached.
"""

import threading

import pytest

from tessera import alphabet
from tessera.alphabet import ENGINE_METHODS, GAUSSIAN_SOURCE, set_alphabet_engine, use_alphabet_engine


class _Named:
    """An engine whose ``gaussian_source`` answers with its own name and declines the rest."""

    def __init__(self, name):
        self.name = name

    def gaussian_source(self, count, sigma):
        return (self.name,)

    def __getattr__(self, method):
        if method not in ENGINE_METHODS:
            raise AttributeError(method)
        return lambda *args: None


@pytest.fixture(autouse=True)
def reference(monkeypatch):
    monkeypatch.setattr(alphabet, "_ENGINE", None)


@pytest.mark.parametrize("engine", [False, 0, "", object(), alphabet])
def test_an_object_that_is_not_an_engine_is_refused(engine):
    with pytest.raises(TypeError, match="lacks"):
        set_alphabet_engine(engine)
    with pytest.raises(TypeError, match="lacks"):
        with use_alphabet_engine(engine):
            pass
    assert alphabet._active_engine() is None
    assert GAUSSIAN_SOURCE(0) == ()


def test_a_declining_engine_leaves_the_reference_result():
    expected = GAUSSIAN_SOURCE(5, 2.0)

    class Declines(_Named):
        def gaussian_source(self, count, sigma):
            return None

    with use_alphabet_engine(Declines("declines")):
        assert GAUSSIAN_SOURCE(5, 2.0) == expected


def test_set_returns_the_engine_it_replaces():
    first, second = _Named("first"), _Named("second")
    assert set_alphabet_engine(first) is None
    assert set_alphabet_engine(second) is first
    assert GAUSSIAN_SOURCE(1) == ("second",)
    assert set_alphabet_engine(None) is second
    assert GAUSSIAN_SOURCE(1) != ("second",)


def test_overlapping_scopes_in_two_threads_never_see_each_other():
    """Thread A enters, B enters, A leaves while B is still inside: each sees only its own."""
    process = _Named("process")
    set_alphabet_engine(process)
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen, errors = {}, []
    bound = 30.0

    def run(name, enter, wait_before_exit, after_exit):
        try:
            with use_alphabet_engine(_Named(name)):
                enter.set()
                assert wait_before_exit.wait(bound)
                seen[name] = GAUSSIAN_SOURCE(1)
            if after_exit is not None:
                after_exit.set()
            seen[name + " after"] = GAUSSIAN_SOURCE(1)
        except BaseException as error:  # noqa: BLE001 -- surfaced in the main thread below
            errors.append(error)

    a = threading.Thread(target=run, args=("a", a_in, b_in, a_out))
    b = threading.Thread(target=run, args=("b", b_in, a_out, None))
    a.start()
    assert a_in.wait(bound)
    b.start()
    a.join(bound)
    b.join(bound)
    assert not errors, errors
    assert seen == {"a": ("a",), "a after": ("process",), "b": ("b",), "b after": ("process",)}
    assert GAUSSIAN_SOURCE(1) == ("process",)
    assert alphabet._ENGINE is process
