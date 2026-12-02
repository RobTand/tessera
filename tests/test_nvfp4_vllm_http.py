import pytest

from experiments.fp4_reeval.live_http import energy_joules


def test_integrates_power_only_during_requests():
    samples = [(0, 20), (2, 60), (5, 30)]
    assert energy_joules(samples, 1, 4) == pytest.approx(50 + 100)
    with pytest.raises(ValueError, match="cover"):
        energy_joules(samples, 1, 6)


def test_counts_exclude_warmup_and_require_each_decode_layer():
    from experiments.fp4_reeval.route_counts import count_requests

    requests = [dict(start=1, end=2, scored=False, prompt=17, cached=0, status=200),
                dict(start=3, end=4, scored=True, prompt=17, cached=16, status=200)]
    events = [[0, 512, 2, 100], [1.3, 17, 2, 22], [1.4, 17, 2, 18],
              [3.2, 1, 2, 8], [3.3, 1, 2, 8], [5, 1, 2, 8]]
    assert count_requests(requests, events, 2, 2) == {
        "prefix_fill_or_prime": {"layer_calls": 2, "projection_calls": 40},
        "scored_decode": {"layer_calls": 2, "projection_calls": 16}}
    with pytest.raises(ValueError, match="decode"):
        count_requests(requests, events[:4], 2, 2)
    with pytest.raises(ValueError, match="terms"):
        count_requests(requests, events, 1, 2)
