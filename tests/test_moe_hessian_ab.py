"""The two-arm routing-weighted-Hessian gate (tessera#2910), at test scale.

Runs the real LDLQ encoder.  ``scale_refit=0`` because this file tests the
wiring and the arms' bookkeeping, not refit quality (AGENTS.md).
"""
import json
import os

import pytest
import torch

from tessera.errors import GrammarError
from tessera.moe_hessian_ab import (disk_write_guard, main, run_layer, synthetic_layer)

SHAPE = dict(experts=4, width=256, inter=32, rank=32, calib_tokens=1024, heldout_tokens=1024)
RUN = dict(rungs=(320,), scale_refit=0)


def test_specialised_experts_are_served_better_by_their_own_hessian_at_equal_bytes():
    report = run_layer(synthetic_layer("s", seed=0, **SHAPE), **RUN)
    (row,) = report["rungs"]
    assert row["A"]["bytes"] == row["B"]["bytes"] > 0
    assert 2.0 <= row["bpp"] <= 3.0
    for key in ("gate_up_err", "layer_err", "kl"):
        assert row["B_over_A"][key] < 1.0, row


def test_uniform_routing_is_a_null_control_the_arms_tie_on():
    report = run_layer(synthetic_layer("u", seed=0, routing="uniform", **SHAPE), **RUN)
    (row,) = report["rungs"]
    # p = 1/E is exact in binary at E = 4, so H_routed is H_shared to the bit and
    # both arms encode the same factors: every score and byte count is equal.
    assert row["A"] == row["B"], row
    assert set(row["B_over_A"].values()) == {1.0}


def test_the_stream_behind_a_run_wrote_nothing_and_says_what_it_held():
    layer = synthetic_layer("s", seed=0, **SHAPE)
    square = 8 * 256 * 256
    report = run_layer(layer, budget_bytes=3 * square + 4 * 256 * 256 + 2 * square, **RUN)
    for arm in ("A", "B"):
        stream = report["stream"][arm]
        assert stream["disk_write_attempts"] == 0
        assert (stream["passes"], stream["chunk"]) == (2, 2)
        assert stream["peak_bytes"] <= 5 * square + 4 * 256 * 256


def test_the_write_guard_sees_the_writes_it_exists_to_rule_out(tmp_path):
    path = str(tmp_path / "x")
    with disk_write_guard() as attempts:
        with open(path, "w") as handle:
            handle.write("x")
        os.close(os.open(path, os.O_WRONLY))
        torch.save(torch.zeros(1), str(tmp_path / "t.pt"))
        with open(path) as handle:
            handle.read()
    assert {kind for kind, *_ in attempts} == {"open", "os.open", "torch.save"}
    assert ("open", path, "w") in attempts
    assert not any(a[0] == "open" and a[2] == "r" for a in attempts)     # a read is not a write


def test_the_cli_writes_a_verdict_and_refuses_two_epsilons(tmp_path):
    out = tmp_path / "verdict.json"
    code = main(["--layers", "1", "--experts", "4", "--rank", "32", "--calib-tokens", "512",
                 "--heldout-tokens", "512", "--inter", "32", "--rungs", "320", "--scale-refit", "0",
                 "--token-eps", "0.01", "--out", str(out)])
    verdict = json.loads(out.read_text())
    assert code == 0 and verdict["B_wins"] is True
    assert verdict["layers"][0]["eps"] == pytest.approx(0.01 / 1.01)
    with pytest.raises(GrammarError, match="not both"):
        main(["--eps", "0.01", "--token-eps", "0.01", "--out", str(out)])


def test_a_layer_that_cannot_hold_its_experts_is_refused():
    with pytest.raises(GrammarError, match="do not fit"):
        synthetic_layer("x", seed=0, experts=16, width=256, rank=32)
