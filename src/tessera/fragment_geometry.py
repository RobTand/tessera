"""Host geometry shared by the register-direct packer, loader and export price."""

from .errors import GrammarError
from .fragment_rates import FRAGMENT_RATES, FRAGMENT_WINDOW, history_lanes

TILE_ROWS = 128
KSTEP = 32


def rates_per_step(rates, cols: int) -> list[int]:
    if len(rates) != cols:
        raise GrammarError(f"{len(rates)} rates for {cols} fragment columns")
    step_rates = []
    for start in range(0, cols, KSTEP):
        rate = rates[start]
        if rate not in FRAGMENT_RATES:
            raise GrammarError(f"rate {rate} is not in {FRAGMENT_RATES} at k-step {start // KSTEP}")
        if any(r != rate for r in rates[start:start + KSTEP]):
            raise GrammarError(f"rate changes inside k-step {start // KSTEP}")
        step_rates.append(rate)
    return step_rates


def ordered_slots(rates, cols, groups):
    if cols <= 0 or cols % (KSTEP * groups):
        raise GrammarError(f"fragment cols must be a positive multiple of {KSTEP * groups}")
    step_rates = rates_per_step(rates, cols)
    permutation = sorted(range(len(step_rates)), key=step_rates.__getitem__)
    ordered = [step_rates[i] for i in permutation]
    slots = ordered[::groups]
    if len(ordered) % groups or any(ordered[offset::groups] != slots for offset in range(1, groups)):
        raise GrammarError("down needs an even 32-column group count at each rate")
    return permutation, slots
