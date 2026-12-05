"""``trellis.body_bits_total`` is the per-column sum of ``body_bits``, in closed form.

The layout prices the BODY plane with it, so any input where the two disagree
-- in value, in type, or in which error they raise -- would move a plane count.
"""

import random
from fractions import Fraction

import pytest

from tessera.errors import GrammarError
from tessera.trellis import body_bits, body_bits_total

_EDGES = [0, 1, 2, 3, -1, -(1 << 63), (1 << 63) - 1, 1 << 64, 10**4300, True, False,
          0.5, float("nan"), float("inf"), -0.0, Fraction(3, 2)]


def _outcome(fn):
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 -- the outcome is what is compared
        return type(exc), str(exc)
    # ``repr`` keeps NaN comparable; a huge int is compared as a value, since its repr is refused.
    return type(value), repr(value) if isinstance(value, float) else value


def _cases(count, seed=2255):
    rng = random.Random(seed)
    for _ in range(count):
        shape = rng.random()
        if shape < 0.6:
            rates = [rng.choice((1, 2, 3)) for _ in range(rng.randrange(0, 600))]
        elif shape < 0.8:
            rates = [rng.randrange(-(1 << 40), 1 << 40) for _ in range(rng.randrange(0, 40))]
        else:
            rates = [rng.choice(_EDGES + [rng.randrange(-9, 9)]) for _ in range(rng.randrange(0, 6))]
        rates = tuple(rates) if rng.random() < 0.9 else rates
        span = rng.choice((1, 1, 2, 3, 4, 0, -1, rng.choice(_EDGES)))
        positions = rng.choice((rng.randrange(0, 1 << 14), rng.randrange(-64, 64), rng.choice(_EDGES)))
        if type(span) is int and span >= 1 and type(positions) is int and rng.random() < 0.7:
            positions -= positions % span
        yield rates, positions, span


def test_closed_form_matches_the_per_column_sum():
    agreed = 0
    for rates, positions, span in _cases(4000):
        reference = _outcome(lambda: sum(body_bits(rate, positions, span) for rate in rates))
        assert _outcome(lambda: body_bits_total(rates, positions, span)) == reference, (rates[:8], positions, span)
        agreed += reference[0] is int
    assert agreed > 1500


class _Seven(int):
    """An int whose reflected product the per-column sum calls and the closed form must not skip."""

    def __rmul__(self, other):
        return 7


def test_an_int_subclass_takes_the_per_column_sum():
    rates = (_Seven(2),)
    reference = sum(body_bits(rate, 8, 1) for rate in rates)
    assert reference == 7 * 8  # 1 * _Seven(2) is 7 by __rmul__; the closed form would give 2 * 8
    assert body_bits_total(rates, 8) == reference


class _RaisingRmul(int):
    """An int subclass whose reflected product raises if evaluated before geometry checks."""

    def __rmul__(self, other):
        raise RuntimeError("rate multiplied before geometry check")


class _RaisingFloorDiv(int):
    """An int subclass whose floor division raises if evaluated before rate multiplication."""

    def __floordiv__(self, other):
        raise ZeroDivisionError("positions floor-divided before rate multiplication")


def test_body_bits_validates_geometry_before_rate_multiplication():
    with pytest.raises(GrammarError, match="not a whole number of span-2 super-symbols"):
        body_bits(_RaisingRmul(2), 3, 2)
    with pytest.raises(GrammarError, match="not a whole number of span-2 super-symbols"):
        body_bits_total((_RaisingRmul(2),), 3, 2)


def test_body_bits_multiplies_rate_before_floor_division():
    with pytest.raises(RuntimeError, match="rate multiplied before geometry check"):
        body_bits(_RaisingRmul(2), _RaisingFloorDiv(4), 2)
    with pytest.raises(RuntimeError, match="rate multiplied before geometry check"):
        body_bits_total((_RaisingRmul(2),), _RaisingFloorDiv(4), 2)


def test_a_lazy_schedule_is_refused_at_its_first_rate():
    """The per-column sum refuses span 0 at the first rate; a later element is never drawn."""

    def schedule():
        yield 2
        raise AssertionError("drew a second rate")

    with pytest.raises(GrammarError, match="span must be positive, got 0"):
        sum(body_bits(rate, 8, 0) for rate in schedule())
    with pytest.raises(GrammarError, match="span must be positive, got 0"):
        body_bits_total(schedule(), 8, 0)


def test_closed_form_accepts_any_iterable_once():
    assert body_bits_total(iter((1, 2, 3)), 8) == body_bits(1, 8) + body_bits(2, 8) + body_bits(3, 8)
    assert body_bits_total((r for r in (2, 2)), 8, 2) == 2 * body_bits(2, 8, 2)
