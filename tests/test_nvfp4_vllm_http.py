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


def test_gpu_counter_attestation_verifies_every_layer_and_terms():
    from experiments.fp4_reeval.route_counts import verify_gpu_counters

    requests = [
        dict(start=1, end=2, scored=False, prompt=17, cached=0, status=200),
        dict(start=3, end=4, scored=True, prompt=17, cached=16, status=200),
    ]
    before = {
        "terms": 2,
        "activation": "silu",
        "layers": {
            "model.layers.2.feed_forward.experts": [1, 512, 1024, 10],
            "model.layers.3.feed_forward.experts": [1, 512, 1024, 10],
        },
    }
    after = {
        "terms": 2,
        "activation": "silu",
        "layers": {
            "model.layers.2.feed_forward.experts": [3, 530, 1060, 10],
            "model.layers.3.feed_forward.experts": [3, 530, 1060, 10],
        },
    }
    summary = verify_gpu_counters(before, after, requests, terms=2, routed_layers=2)
    assert summary == {
        "routed_layers": 2,
        "terms": 2,
        "requests": 2,
        "scored_requests": 1,
        "layer_calls_per_layer": 2,
        "active_tokens_per_layer": 18,
        "active_token_terms_per_layer": 36,
        "total_layer_calls": 4,
        "total_active_tokens": 36,
        "total_active_token_terms": 72,
        "startup_padded_calls_per_layer": 10,
    }

    bad_terms = {
        **after,
        "layers": {
            "model.layers.2.feed_forward.experts": [3, 530, 1042, 10],
            "model.layers.3.feed_forward.experts": [3, 530, 1042, 10],
        },
    }
    with pytest.raises(ValueError, match="terms"):
        verify_gpu_counters(before, bad_terms, requests, terms=2, routed_layers=2)

    bad_tokens = {
        **after,
        "layers": {
            "model.layers.2.feed_forward.experts": [3, 529, 1058, 10],
            "model.layers.3.feed_forward.experts": [3, 529, 1058, 10],
        },
    }
    with pytest.raises(ValueError, match="active tokens"):
        verify_gpu_counters(before, bad_tokens, requests, terms=2, routed_layers=2)

    missing_layer = {
        **after,
        "layers": {"model.layers.2.feed_forward.experts": [3, 530, 1060, 10]},
    }
    with pytest.raises(ValueError, match="layers"):
        verify_gpu_counters(before, missing_layer, requests, terms=2, routed_layers=2)

    bad_decode = [requests[0], {**requests[1], "cached": 15}]
    with pytest.raises(ValueError, match="decode"):
        verify_gpu_counters(before, after, bad_decode, terms=2, routed_layers=2)
