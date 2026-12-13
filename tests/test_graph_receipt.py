"""CPU checks for ``tessera.graph_receipt``: the graph-equals-eager rule and ``verify``."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tessera import graph_receipt as gr

IMAGE = "localhost/prismaquant/spark-vllm-nccl230@sha256:" + "5be13705" + "0" * 56
RELEASE_CC = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}


def _arm(name="rGR", members=48, replays=1, class_replays=1, cc=None):
    small = dict(mode="FULL", tokens=1, num_reqs=1, max_seq_len=2048,
                 uniform_token_count=1, max_query_len=None, num_active_loras=0, num_ubatches=1)
    large = dict(small, tokens=8, num_reqs=4, max_seq_len=8448, uniform_token_count=2)
    owners = {
        "ModelCudaGraphManager@a": dict(capture_complete=True, capture_error=None,
                                       captured=[small, large], replay_failures=[],
                                       replays=[dict(small, count=replays),
                                                dict(large, count=class_replays)]),
        "ModelCudaGraphManager@b": dict(capture_complete=True, capture_error=None,
                                       captured=[small], replay_failures=[],
                                       replays=[dict(small, count=1)]),
    }
    return {
        "name": name, "execution": "graph", "compilation_config": cc or dict(RELEASE_CC),
        "image": IMAGE, "src_sha256": "s" * 64,
        "dispatch_attempt": "a" * 32,
        "speculative_tokens": 0,
        "max_model_len": 8448, "max_num_seqs": 8, "tensor_parallel_size": 1,
        "graph": {"processes": [dict(rank=0, emitter_rank=0, pid=1, final=True,
                                     attempt="a" * 32, owner_evidence=owners)],
                  "managers": {"ModelCudaGraphManager": {"captured_sizes": [1, 2, 4, 8],
                                                         "replayed_sizes": {"1": replays, "2": 3,
                                                                            "4": 2, "8": 1}}},
                  "classes": {"captured": {"ModelCudaGraphManager": {"2048": 4, "8448": 4}},
                              "replays": {"ModelCudaGraphManager|2048": 40,
                                          "ModelCudaGraphManager|8448": class_replays}}},
        "passes": [{"name": name, "members": members, "choices": 48},
                   {"name": f"{name}-r2", "members": 48, "choices": 48}],
    }


def _receipt(*arms, fabric="none"):
    # Supply the population context required by the repaired receipt gate without
    # weakening any of the existing scope, fabric, replay or tampering assertions.
    arms = list(arms) or [_arm()]
    eager = []
    for name in ("rE1", "rE2"):
        record = _arm(name=name)
        record.update(execution="eager", compilation_config=None,
                      tensor_parallel_size=arms[0]["tensor_parallel_size"])
        eager.append(record)
    return gr.finish({"schema": gr.SCHEMA, "runtime": {"image": IMAGE, "fabric": fabric},
                      "model": {"config_sha256": "m" * 64}, "tessera": {"src_sha256": "s" * 64},
                      "equality_set": {"name": "tessera#508", "choices_per_pass": 48,
                                       "script_sha256": "e" * 64},
                      "eager_pool": eager, "arms": arms})


def _serve(**over):
    serve = {"image": IMAGE, "model_config_sha256": "m" * 64, "tessera_src_sha256": "s" * 64,
             "compilation_config": dict(RELEASE_CC), "speculative_tokens": 0,
             "max_model_len": 8448, "max_num_seqs": 8, "tensor_parallel_size": 1,
             "fabric": "none"}
    serve.update(over)
    return serve


def test_an_equal_arm_attests_exactly_its_own_serve():
    receipt = _receipt()
    assert receipt["verdict"] == "equal"
    assert gr.verify(receipt, _serve()) is None
    # Key order is not scope: the canonical spelling compares.
    assert gr.verify(receipt, _serve(compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY",
                                                         "mode": "NONE"})) is None


@pytest.mark.parametrize("field, value", [
    ("tensor_parallel_size", 2), ("max_model_len", 4096), ("max_num_seqs", 4),
    ("speculative_tokens", 1), ("compilation_config", {"cudagraph_mode": "FULL_DECODE_ONLY"}),
    ("image", IMAGE.replace("5be13705", "e813795a")), ("model_config_sha256", "x" * 64),
])
def test_nothing_is_extrapolated_beyond_the_measured_scope(field, value):
    why = gr.verify(_receipt(), _serve(**{field: value}))
    assert why is not None and field in why


@pytest.mark.parametrize("arm, needle", [
    (_arm(members=47), "rGR"),             # one choice off eager
    (_arm(replays=0), "rGR"),              # a captured size never replayed
    (_arm(class_replays=0), "rGR"),        # the long class captured, never replayed
])
def test_a_graph_that_did_not_run_eagers_arithmetic_or_did_not_run_is_not_equal(arm, needle):
    receipt = _receipt(arm)
    assert receipt["verdict"] == "not_equal"
    assert needle in gr.verify(receipt, _serve())


def test_one_unequal_arm_makes_the_receipt_not_equal():
    receipt = _receipt(_arm(), _arm(name="rG1", members=0, cc={"cudagraph_mode": "FULL_DECODE_ONLY"}))
    assert receipt["verdict"] == "not_equal"


def test_an_edited_verdict_is_refused_by_the_rule():
    receipt = _receipt(_arm(members=0))
    forged = copy.deepcopy(receipt)
    forged["verdict"] = "equal"
    forged["arms"][0]["equal"] = True
    forged["attests"] = [gr.attestation(forged, forged["arms"][0])]
    assert "not equal" in gr.verify(forged, _serve())


def test_an_unknown_schema_is_refused():
    assert "schema" in gr.verify({"schema": "x"}, _serve())


def test_a_serve_that_does_not_name_its_scope_is_refused():
    serve = _serve()
    del serve["tensor_parallel_size"]
    assert "does not name" in gr.verify(_receipt(), serve)


@pytest.mark.parametrize("serve", [None, "", 7, [], list(gr.SCOPE_FIELDS), " ".join(gr.SCOPE_FIELDS)])
def test_a_serve_that_is_not_a_mapping_is_refused_with_a_reason_not_an_exception(serve):
    why = gr.verify(_receipt(), serve)
    assert isinstance(why, str) and "serve" in why


@pytest.mark.parametrize("size", [
    True, 0, -1, 1.5, "1", None, pytest.param(-10**5000, id="huge-neg-int"),
])
def test_a_serve_with_a_non_integer_tensor_parallel_size_is_refused(size):
    why = gr.verify(_receipt(), _serve(tensor_parallel_size=size))
    assert isinstance(why, str) and "tensor_parallel_size" in why


class _AmbiguousEq:
    def __eq__(self, other):
        raise ValueError("truth value is ambiguous")


@pytest.mark.parametrize("bad_fabric", [
    pytest.param(10**5000, id="huge-int"),
    pytest.param(_AmbiguousEq(), id="ambiguous-eq"),
])
def test_a_serve_with_a_malformed_fabric_is_refused_with_a_reason_not_an_exception(bad_fabric):
    assert gr.verify(_receipt(), _serve()) is None
    why = gr.verify(_receipt(), _serve(fabric=bad_fabric))
    assert isinstance(why, str) and why


@pytest.mark.parametrize("bad_schema", [
    pytest.param(10**5000, id="huge-int"),
    pytest.param(_AmbiguousEq(), id="ambiguous-eq"),
])
def test_a_receipt_with_a_malformed_schema_is_refused_with_a_reason_not_an_exception(bad_schema):
    why = gr.verify({"schema": bad_schema}, _serve())
    assert isinstance(why, str) and why


def test_a_serve_mapping_that_raises_on_lookup_is_refused_with_a_reason_not_an_exception():
    import configparser
    assert gr.verify(_receipt(), _serve()) is None
    parser = configparser.ConfigParser()
    parser["serve"] = {k: str(v) for k, v in _serve().items()}
    parser["serve"]["fabric"] = "%(missing)s"
    why = gr.verify(_receipt(), parser["serve"])
    assert isinstance(why, str) and "malformed" in why


@pytest.mark.parametrize("damage", [
    lambda r: r["arms"][0].pop("graph"),
    lambda r: r["arms"][0]["passes"][0].pop("members"),
    lambda r: r.pop("runtime"),
    lambda r: r.update(arms="not a list"),
])
def test_a_malformed_receipt_is_refused_with_a_reason_not_an_exception(damage):
    receipt = _receipt()
    damage(receipt)
    why = gr.verify(receipt, _serve())
    assert isinstance(why, str) and "malformed" in why


# ------------------------------------------------------------------ v2: the fabric is scope


def _tp2_arm(**over):
    arm = _arm(**over)
    arm["tensor_parallel_size"] = 2
    processes = arm["graph"]["processes"]
    processes.append(dict(copy.deepcopy(processes[0]), rank=1, emitter_rank=1))
    return arm


@pytest.mark.parametrize("attack", [
    "marginals-only", "missing-rank", "empty-rank", "wrong-rank", "wrong-owner",
    "wrong-process", "duplicate-process", "wrong-bound", "wrong-requests", "wrong-query-len",
    "failed-capture", "incomplete-capture", "failed-replay", "copied-rank", "unfinalized",
    "graph-marked-eager", "eager-marked-graph", "stale-attempt", "missing-attempt",
])
def test_verify_requires_each_captured_tuple_in_its_own_history(attack):
    receipt = _receipt(_tp2_arm(), fabric="socket")
    serve = _serve(tensor_parallel_size=2, fabric="socket")
    assert gr.verify(receipt, serve) is None
    graph = receipt["arms"][0]["graph"]
    first, second = graph["processes"]
    owners = second["owner_evidence"]
    owner = owners["ModelCudaGraphManager@a"]
    if attack == "marginals-only":
        del graph["processes"]
    elif attack == "missing-rank":
        graph["processes"].pop()
    elif attack == "empty-rank":
        owners.clear()
    elif attack == "wrong-rank":
        first["owner_evidence"]["ModelCudaGraphManager@a"]["replays"].append(owner["replays"].pop())
    elif attack == "wrong-owner":
        owners["ModelCudaGraphManager@b"]["replays"].append(owner["replays"].pop())
    elif attack == "wrong-process":
        another_owner = dict(owner, replays=list(owner["replays"]))
        owner["replays"].pop()
        graph["processes"].append(dict(second, pid=2, owner_evidence={
            "ModelCudaGraphManager@a": another_owner}))
    elif attack == "duplicate-process":
        graph["processes"].append(copy.deepcopy(second))
    elif attack == "wrong-bound":
        owner["replays"][0]["max_seq_len"] = 8448
    elif attack == "wrong-requests":
        owner["replays"][0]["num_reqs"] = 2
    elif attack == "wrong-query-len":
        owner["replays"][0]["max_query_len"] = 4
    elif attack == "failed-capture":
        owner["capture_error"] = "capture failed"
    elif attack == "incomplete-capture":
        owner["capture_complete"] = False
    elif attack == "copied-rank":
        graph["processes"][1] = dict(first, rank=1)
    elif attack == "unfinalized":
        second["final"] = False
    elif attack == "graph-marked-eager":
        receipt["arms"][0]["execution"] = "eager"
    elif attack == "eager-marked-graph":
        receipt["eager_pool"][0]["execution"] = "graph"
    elif attack == "stale-attempt":
        second["attempt"] = "b" * 32
    elif attack == "missing-attempt":
        del receipt["arms"][0]["dispatch_attempt"]
    else:
        owner["replay_failures"].append(dict(owner["replays"].pop(), error="replay failed"))
    assert gr.verify(receipt, serve) is not None


@pytest.mark.parametrize("failed", ["captured", "uncaptured"])
def test_verify_refuses_any_recorded_replay_failure(failed):
    """tessera#2433: a recorded failure disqualifies the attempt, even beside full successes."""
    receipt = _receipt()
    assert gr.verify(receipt, _serve()) is None
    owner = receipt["arms"][0]["graph"]["processes"][0]["owner_evidence"]["ModelCudaGraphManager@a"]
    descriptor = dict(owner["captured"][0])
    if failed == "uncaptured":
        descriptor["tokens"] = 16
    owner["replay_failures"].append(dict(descriptor, count=1, error="replay failed"))
    assert len(owner["replays"]) == len(owner["captured"])    # successes still cover every capture
    why = gr.verify(receipt, _serve())
    assert why is not None and "not equal" in why


@pytest.mark.parametrize("count", [float("nan"), float("inf"), -float("inf"), -1, 0, 1.5, True, "1"])
def test_verify_rejects_invalid_replay_counters(count):
    receipt = _receipt()
    assert gr.verify(receipt, _serve()) is None
    process = receipt["arms"][0]["graph"]["processes"][0]
    process["owner_evidence"]["ModelCudaGraphManager@a"]["replays"][0]["count"] = count
    assert gr.verify(receipt, _serve()) is not None


def test_the_schema_is_v2_and_the_fabric_is_scope():
    assert gr.SCHEMA == "tessera.graph_equals_eager.v2"
    assert "fabric" in gr.SCOPE_FIELDS


def test_a_socket_receipt_does_not_attest_a_roce_serve():
    """dec-1005-003356-6ba2: an all-reduce over sockets and one over RoCE are two serves."""
    receipt = _receipt(_tp2_arm(), fabric="socket")
    why = gr.verify(receipt, _serve(tensor_parallel_size=2, fabric="roce"))
    assert why is not None and "fabric" in why
    assert gr.verify(receipt, _serve(tensor_parallel_size=2, fabric="socket")) is None


def test_a_roce_receipt_attests_a_roce_serve():
    receipt = _receipt(_tp2_arm(), fabric="roce")
    assert gr.verify(receipt, _serve(tensor_parallel_size=2, fabric="roce")) is None


@pytest.mark.parametrize("fabric, tp", [("none", 2), ("socket", 1), ("infiniband", 2), (None, 2)])
def test_a_fabric_that_does_not_fit_the_serve_is_refused(fabric, tp):
    """A tensor-parallel serve names socket or roce; a one-rank serve has no fabric ("none")."""
    receipt = _receipt(_tp2_arm() if tp == 2 else _arm(), fabric=fabric)
    why = gr.verify(receipt, _serve(tensor_parallel_size=tp, fabric=fabric))
    assert why is not None and "fabric" in why


def test_a_v1_receipt_stays_readable_but_verifies_no_card():
    receipt = _receipt()
    receipt["schema"] = "tessera.graph_equals_eager.v1"
    del receipt["runtime"]["fabric"]
    assert gr.finish(receipt)["verdict"] == "equal"           # still readable
    why = gr.verify(receipt, _serve())
    assert why is not None and "v1" in why and "fabric" in why


# ------------------------------------------------------------------ Qwen4 (tessera#702 A2, A3)


@pytest.mark.parametrize("text, expected", [
    ({"index_topk": 2048}, {"index_topk": 2048}),                       # GLM-5.3
    ({"indexer_budget": 2048, "indexer_compress_ratio": 4}, {"indexer_budget": 2048}),  # Qwen4
])
def test_the_sparse_threshold_is_read_under_the_models_own_key(text, expected):
    assert gr.sparse_threshold(text) == expected


@pytest.mark.parametrize("text", [{}, {"index_topk": None}, {"indexer_budget": 0},
                                  {"index_topk": 2048, "indexer_budget": 2048}])
def test_a_config_without_exactly_one_sparse_threshold_is_refused(text):
    with pytest.raises(ValueError, match="exactly one positive sparse threshold"):
        gr.sparse_threshold(text)


def test_owner_evidence_with_no_class_split_proves_replay():
    """A Qwen4 serve has no max_seq_len class split, so the observer writes ``max_seq_len: null``
    for the target's and the MTP drafter's graphs; the rule reads that as full coverage."""
    m2 = dict(mode="FULL", tokens=2, num_reqs=1, max_seq_len=None, uniform_token_count=2,
              max_query_len=None, num_active_loras=0, num_ubatches=1)
    m1 = dict(m2, tokens=1, uniform_token_count=1)
    owners = {
        "ModelCudaGraphManager@a": dict(capture_complete=True, capture_error=None, captured=[m2],
                                        replays=[dict(m2, count=9)], replay_failures=[]),
        "SpeculatorCudaGraphManager@b": dict(capture_complete=True, capture_error=None,
                                             captured=[m1], replays=[dict(m1, count=9)],
                                             replay_failures=[]),
    }
    graph = {"processes": [dict(rank=0, emitter_rank=0, pid=7, final=True, attempt="c" * 32,
                                owner_evidence=owners)]}
    assert gr.replayed_everything(graph, 1, "c" * 32) is True
    owners["SpeculatorCudaGraphManager@b"]["replays"] = []
    assert gr.replayed_everything(graph, 1, "c" * 32) is False


# ------------------------------------------------------------------ contract citations (tessera#702 B7)

ROOT = Path(__file__).resolve().parents[1]


def compiled_citation_refusals(contract, read):
    """Every compiled graph_equality record of ``contract`` its receipt does not back.

    ``read(path)`` returns the cited receipt's JSON. The contract validator checks the
    citation's grammar; the wheel ships no docs, so the receipt is checked here, in the tree:
    equal by the rule, on the cell's image, with target replays in the cell's regime.
    """
    return {(cell["id"], entry["receipt"]): why
            for cell in contract["lane_eligibility"]["cells"]
            for entry in cell["evidence"]["kl"]
            if entry["kind"] == "graph_equality" and "compiled" in entry["execution_modes"]
            and (why := gr.citation_refusal(read(entry["receipt"]), image=cell["runtime"]["image"],
                                            regime=cell["regime"]))}


def _read_tree(path):
    return json.loads((ROOT / path).read_text())


def test_every_compiled_graph_equality_citation_is_an_equal_v2_receipt():
    contract = json.loads((ROOT / "src/tessera/serving/runtime_contract.json").read_text())
    assert compiled_citation_refusals(contract, _read_tree) == {}


def _mtp_only(receipt):
    """The receipt with every graph arm's target replays cut to the M = 2 (batch) graphs."""
    for arm in receipt["arms"]:
        for process in arm["graph"]["processes"]:
            owners = process["owner_evidence"]
            for key in list(owners):
                kept = [r for r in owners[key]["captured"] if r["uniform_token_count"] == 2]
                if not kept:
                    del owners[key]
                    continue
                owners[key]["captured"] = kept
                owners[key]["replays"] = [r for r in owners[key]["replays"]
                                          if r["uniform_token_count"] == 2]
    return gr.finish(receipt)


@pytest.mark.parametrize("regime", ["decode", "batch"])
def test_a_citation_must_match_the_cells_image_and_regime(regime):
    receipt = _receipt()
    assert gr.replayed_regimes(receipt["arms"][0]) == {"decode", "batch"}
    assert gr.citation_refusal(receipt, image=IMAGE, regime=regime) is None
    other = IMAGE.replace("5be13705", "e813795a")
    assert "not the cell's" in gr.citation_refusal(receipt, image=other, regime=regime)
    mtp = _mtp_only(_receipt())
    assert mtp["verdict"] == "equal" and gr.replayed_regimes(mtp["arms"][0]) == {"batch"}
    why = gr.citation_refusal(mtp, image=IMAGE, regime=regime)
    assert why is None if regime == "batch" else "replayed no target decode graph" in why


def test_the_replay_regime_is_the_forwards_total_rows():
    """Four one-token requests are a four-row forward: the batch regime, as regime_of_m reads it,
    never decode."""
    arm = _arm()
    four = dict(mode="FULL", tokens=4, num_reqs=4, max_seq_len=None, uniform_token_count=1,
                max_query_len=None, num_active_loras=0, num_ubatches=1)
    for owner in arm["graph"]["processes"][0]["owner_evidence"].values():
        owner.update(captured=[four], replays=[dict(four, count=3)])
    assert gr.replayed_regimes(arm) == {"batch"}


def test_a_citation_of_an_unequal_or_v1_receipt_is_refused():
    cell = {"id": "c", "regime": "decode", "runtime": {"image": IMAGE}, "evidence": {"kl": [
        {"kind": "graph_equality", "execution_modes": ["compiled"], "receipt": "r.json"}]}}
    contract = {"lane_eligibility": {"cells": [cell]}}
    assert compiled_citation_refusals(contract, lambda _: _receipt()) == {}
    unequal = _receipt(_arm(members=47))
    assert "not equal" in compiled_citation_refusals(contract, lambda _: unequal)[("c", "r.json")]
    v1 = {**_receipt(), "schema": gr.SCHEMA_V1}
    assert gr.SCHEMA_V1 in compiled_citation_refusals(contract, lambda _: v1)[("c", "r.json")]
    # An eager graph_equality record cites the open gap (prose) and is not read here.
    cell["evidence"]["kl"][0]["execution_modes"] = ["eager"]
    assert compiled_citation_refusals(contract, lambda _: unequal) == {}


# ------------------------------------------------------------------ shared arm scope (tessera#1226)


@pytest.mark.parametrize("field", gr.SHARED_ARM_SCOPE)
def test_a_mixed_scope_receipt_is_not_one_measurement(field):
    """An eager pool measured at another scope does not judge the graph arm: finish and verify
    read one rule, and only the compilation config may differ between arms."""
    receipt = _receipt()
    receipt["eager_pool"][0][field] = 99
    assert gr.finish(copy.deepcopy(receipt))["verdict"] == "not_equal"
    why = gr.verify(receipt, _serve())
    assert "not one measurement" in why and f"differing ['{field}']" in why
    receipt = _receipt()
    del receipt["eager_pool"][1][field]
    assert f"missing ['{field}']" in gr.verify(receipt, _serve())
    # The compilation config is what separates the arms: it differs by design.
    assert _receipt()["eager_pool"][0]["compilation_config"] is None
    assert gr.verify(_receipt(), _serve()) is None


@pytest.mark.parametrize("field, value", [("image", IMAGE.replace("5be13705", "e813795a")),
                                          ("src_sha256", "t" * 64)])
def test_an_arm_from_another_image_or_tree_is_not_this_receipts_measurement(field, value):
    receipt = _receipt()
    assert gr.verify(receipt, _serve()) is None
    copies = {name: receipt[block][key] for name, block, key in gr.ARM_HEADER_FIELDS}
    assert receipt["eager_pool"][1][field] == copies[field]
    receipt["eager_pool"][1][field] = value
    assert gr.finish(copy.deepcopy(receipt))["verdict"] == "not_equal"
    assert f"differing ['{field}']" in gr.verify(receipt, _serve())
    receipt = _receipt()
    del receipt["arms"][0][field]
    assert f"missing ['{field}']" in gr.verify(receipt, _serve())
    receipt = _receipt()
    receipt["runtime"]["image"] = None
    assert "malformed receipt header" in gr.verify(receipt, _serve())
