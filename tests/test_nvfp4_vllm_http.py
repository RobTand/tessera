import pytest

from experiments.fp4_reeval.live_http import energy_joules


def test_integrates_power_only_during_requests():
    samples = [(0, 20), (2, 60), (5, 30)]
    assert energy_joules(samples, 1, 4) == pytest.approx(50 + 100)
    with pytest.raises(ValueError, match="cover"):
        energy_joules(samples, 1, 6)
