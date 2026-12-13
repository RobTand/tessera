"""The two-arm routing-weighted-Hessian gate (tessera#2910), at test scale.

Runs the real LDLQ encoder.  ``scale_refit=0`` because this file tests the
wiring and the arms' bookkeeping, not refit quality (AGENTS.md).
"""
import builtins
import dataclasses
import hashlib
import io
import json
import os
import threading
from types import SimpleNamespace
import weakref

import pytest
import torch

import tessera.moe_hessian_ab as ab

from tessera.errors import GrammarError, SchemaError
from tessera.moe_hessian_ab import (disk_write_guard, main, run_ab, run_layer, synthetic_layer)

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


TINY = dict(SHAPE, calib_tokens=256, heldout_tokens=256)


# --- an A/B over nothing has no verdict --------------------------------------

def test_no_layers_or_no_rungs_has_no_verdict():
    with pytest.raises(GrammarError, match="no layers"):
        run_ab([], **RUN)
    layer = synthetic_layer("s", seed=0, **TINY)
    for rungs in ((), iter(())):
        with pytest.raises(GrammarError, match="rungs"):
            run_ab([layer], rungs=rungs, scale_refit=0)
    with pytest.raises(GrammarError, match="rungs"):
        run_ab([layer], rungs=(320, 320), scale_refit=0)


def test_a_one_shot_rung_iterator_serves_every_layer():
    layers = [synthetic_layer(f"s{i}", seed=i, **TINY) for i in range(2)]
    report = run_ab(layers, rungs=iter((320,)), scale_refit=0)
    assert [[r["q256"] for r in rep["rungs"]] for rep in report["layers"]] == [[320], [320]]


def test_the_cli_refuses_zero_layers_and_an_empty_rung_list(tmp_path):
    out = str(tmp_path / "v.json")
    with pytest.raises(GrammarError, match="--layers"):
        main(["--layers", "0", "--out", out])
    with pytest.raises(GrammarError, match="rungs"):
        main(["--layers", "1", "--rungs", "", "--out", out])
    assert not os.path.exists(out)


@pytest.mark.parametrize("source", ["calibration", "heldout"])
def test_an_empty_token_source_is_refused(source):
    layer = dataclasses.replace(synthetic_layer("s", seed=0, **TINY), **{source: lambda: iter(())})
    with pytest.raises(GrammarError, match="no calibration tokens|held-out source"):
        run_layer(layer, **RUN)


# --- held-out batches are checked against the layer ---------------------------

def _heldout(layer, mutate):
    def source():
        for x, p in layer.heldout():
            yield mutate(x.clone(), p.clone())
    return dataclasses.replace(layer, heldout=source)


@pytest.mark.parametrize("name, mutate, field", [
    ("extra expert column", lambda x, p: (x, torch.cat([p, p[:, :1]], 1)), "routing_weights"),
    ("missing expert column", lambda x, p: (x, p[:, :-1]), "routing_weights"),
    ("narrow inputs", lambda x, p: (x[:, :-1], p), "inputs"),
    ("negative weight", lambda x, p: (x, p.index_put_((torch.tensor([0]), torch.tensor([1])), torch.tensor(-0.5))), "routing_weights"),
    ("nan weight", lambda x, p: (x, p.index_put_((torch.tensor([0]), torch.tensor([1])), torch.tensor(float("nan")))), "routing_weights"),
    ("nan input", lambda x, p: (x.index_put_((torch.tensor([0]), torch.tensor([1])), torch.tensor(float("nan"))), p), "inputs"),
    ("complex input", lambda x, p: (x.to(torch.complex64), p), "inputs"),
])
def test_a_malformed_heldout_batch_is_refused_by_field(name, mutate, field):
    layer = _heldout(synthetic_layer("s", seed=0, **TINY), mutate)
    with pytest.raises(GrammarError, match=field):
        run_layer(layer, **RUN)


def test_last_arm_cannot_change_heldout_routing():
    layer = synthetic_layer("s", seed=0, **TINY)
    passes = iter((1, 1, 2))

    def heldout():
        for x, p in layer.heldout():
            yield x, p * next(passes)

    with pytest.raises(GrammarError, match="not replayable"):
        run_layer(dataclasses.replace(layer, heldout=heldout), **RUN)


def test_compensating_gate_and_up_byte_changes_fail(monkeypatch):
    layer = synthetic_layer("s", seed=0, **TINY)
    encode = ab.encode_linears_planes
    sizes = []

    def mixed(weights, **kwargs):
        pair = encode(weights, **kwargs)
        # Swap the larger payload between gate and up. Both totals stay equal.
        projection = int(len(sizes) >= layer.gate.shape[0])
        pair[projection] = encode(weights, **dict(kwargs, q256=448))[projection]
        sizes.append([unit.exact_bytes for unit, _, _ in pair])
        return pair

    monkeypatch.setattr(ab, "encode_linears_planes", mixed)
    with pytest.raises(GrammarError, match="expert 0 gate") as error:
        run_layer(layer, **RUN)
    a, b = sizes[0], sizes[layer.gate.shape[0]]
    assert sum(a) == sum(b) and a[0] != b[0]
    assert f"{a[0]} vs {b[0]}" in str(error.value)


def test_scoring_refuses_a_corrupt_up_blob(monkeypatch):
    encode = ab.encode_linears_planes

    def corrupt(*args, **kwargs):
        pair = encode(*args, **kwargs)
        up, unit, forests = pair[1]
        blob = up.blob[:-1] + bytes([up.blob[-1] ^ 1])
        pair[1] = dataclasses.replace(up, blob=blob), unit, forests
        return pair

    monkeypatch.setattr(ab, "encode_linears_planes", corrupt)
    with pytest.raises(SchemaError, match="payload digest"):
        run_layer(synthetic_layer("s", seed=0, **TINY), **RUN)


def test_streamed_scale_and_layer_receipts(monkeypatch):
    layer = synthetic_layer("s", seed=0, **TINY, batch=97, vocab=5)
    x, p = (torch.cat(t).double() for t in zip(*layer.heldout()))
    gate, up = (x @ w.double().mT for w in (layer.gate, layer.up))
    outputs = (torch.nn.functional.silu(gate) * up) @ layer.down.double().mT
    logits = (p.T.unsqueeze(-1) * outputs).sum(0) @ layer.readout.double().T
    expected = logits.std().item()
    cat = torch.cat

    def no_logit_cat(tensors, *args, **kwargs):
        assert tensors[0].shape != (97, 5), "held-out logits were concatenated"
        return cat(tensors, *args, **kwargs)

    def digest(source):
        return hashlib.sha256(b"".join(
            f"{t.dtype} {tuple(t.shape)}\n".encode() + t.numpy().tobytes()
            for pair in source() for t in pair)).hexdigest()

    monkeypatch.setattr(torch, "cat", no_logit_cat)
    report = run_layer(layer, **RUN)
    scale = report["kl_scale"]
    assert scale["target_std"] == 2.0
    assert scale["ref_logit_std"] == pytest.approx(expected, abs=1e-12)
    assert scale["temperature"] == 2.0 / scale["ref_logit_std"]
    assert report["heldout_sha256"] == digest(layer.heldout)
    for arm, stream in report["stream"].items():
        assert stream["calibration_sha256"] == digest(layer.calibration)
        row = report["rungs"][0][arm]
        assert len(row["unit_bytes"]) == layer.gate.shape[0]
        assert sum(u["gate"] + u["up"] for u in row["unit_bytes"]) == row["bytes"]


def test_rss_includes_both_heldout_scores(monkeypatch):
    layer = synthetic_layer("s", seed=0, **TINY)
    completed = []

    def heldout():
        yield from layer.heldout()
        completed.append(1)

    monkeypatch.setattr(ab.resource, "getrusage",
                        lambda _: SimpleNamespace(ru_maxrss=len(completed), ru_oublock=0))
    report = run_layer(dataclasses.replace(layer, heldout=heldout), **RUN)
    assert report["ru_maxrss"] == 3
    assert report["ru_maxrss_after_encode"] == 1


@pytest.mark.parametrize("vocab", [1, 2])
def test_undefined_logit_scale_is_refused(vocab):
    layer = synthetic_layer("s", seed=0, vocab=vocab, **dict(TINY, heldout_tokens=1))
    if vocab == 2:
        layer.readout.fill_(float("inf"))
    with pytest.raises(GrammarError, match="logit"):
        run_layer(layer, **RUN)


# --- factors live one at a time ------------------------------------------------

def test_a_run_holds_one_ldl_factor_at_a_time_and_factors_the_shared_hessian_once(monkeypatch):
    real, born, live = ab.block_ldl, [], []

    def watching(H, block):
        L = real(H, block)
        born.append(1)
        live.append(sum(ref() is not None for ref in refs))
        refs.append(weakref.ref(L))
        return L

    refs = []
    monkeypatch.setattr(ab, "block_ldl", watching)
    layer = synthetic_layer("s", seed=0, **TINY)
    run_layer(layer, **RUN)
    experts = layer.gate.shape[0]
    assert len(born) == 1 + experts                    # arm A once, arm B once per expert
    assert max(live) == 0                              # each is gone before the next is made


# --- the write guard ----------------------------------------------------------

def test_the_guard_restores_each_callable_to_its_own_original(monkeypatch):
    real_open = builtins.open
    distinct = lambda *a, **k: real_open(*a, **k)  # noqa: E731 - an io.open that is not builtins.open
    monkeypatch.setattr(io, "open", distinct)
    before = (builtins.open, io.open, os.open, torch.save)
    assert io.open is not builtins.open
    with disk_write_guard():
        pass
    assert (builtins.open, io.open, os.open, torch.save) == before


def test_nested_guards_share_one_install_and_the_outer_keeps_recording(tmp_path):
    before = (builtins.open, io.open, os.open, torch.save)
    path = str(tmp_path / "x")
    with disk_write_guard() as outer:
        with disk_write_guard() as inner:
            open(path, "w").close()
        assert len(inner) == 1 and len(outer) == 1
        open(path, "a").close()                       # the outer guard is still live
    assert len(outer) == 2 and len(inner) == 1
    assert (builtins.open, io.open, os.open, torch.save) == before


def test_overlapping_guards_on_two_threads_restore_the_originals_once(tmp_path):
    before = (builtins.open, io.open, os.open, torch.save)
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def first():
        with disk_write_guard() as attempts:
            a_in.set()
            assert b_in.wait(30)
        a_out.set()
        seen["a"] = attempts

    def second():
        assert a_in.wait(30)
        with disk_write_guard() as attempts:
            b_in.set()
            assert a_out.wait(30)                      # the first guard has already exited
            open(str(tmp_path / "y"), "w").close()
        seen["b"] = attempts

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert (builtins.open, io.open, os.open, torch.save) == before
    assert seen["a"] == [] and len(seen["b"]) == 1      # the write happened after the first exit


def test_a_guard_restores_the_originals_when_its_body_raises():
    before = (builtins.open, io.open, os.open, torch.save)
    with pytest.raises(RuntimeError, match="boom"):
        with disk_write_guard():
            raise RuntimeError("boom")
    assert (builtins.open, io.open, os.open, torch.save) == before
    with disk_write_guard() as attempts:                # and the next one starts clean
        pass
    assert attempts == []


@pytest.mark.parametrize("field", ["calibration", "heldout"])
def test_arms_refuse_resampled_tokens(field):
    layer = synthetic_layer("s", seed=0, **TINY)
    source = getattr(layer, field)
    calls = 0

    def resampled():
        nonlocal calls
        calls += 1
        for x, p in source():
            yield (x if calls == 1 else x.flip(0)), p

    with pytest.raises(GrammarError, match="not replayable"):
        run_layer(dataclasses.replace(layer, **{field: resampled}), **RUN)


def test_zero_kl_tie_has_no_ratio_or_win():
    layer = synthetic_layer("s", seed=0, **TINY)
    tied = dataclasses.replace(layer, readout=layer.readout[:1].repeat(2, 1))
    report = run_ab([tied], **RUN)
    row, = report["layers"][0]["rungs"]
    assert row["A"]["kl"] == row["B"]["kl"] == 0
    assert row["B_over_A"]["kl"] is None and not report["B_wins"]
    with pytest.raises(GrammarError, match="temperature"):
        run_layer(dataclasses.replace(tied, readout=torch.zeros_like(tied.readout)), **RUN)
