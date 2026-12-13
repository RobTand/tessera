"""Use raw producer evidence and independent verifier receipts for #1258."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import runpy
import shlex
import sys
import urllib.request

import pytest

from tessera import graph_receipt as gr

from graph_receipt_population_support import (
    _arm, _cases, _digest, _dispatch, _new_inputs, _produce, _serve, _valid, _verifier_receipt, _write,
    inputs as inputs, ATTEMPT, RUNNER,
)


@pytest.fixture(scope="module")
def complete_population(tmp_path_factory):
    _valid(_new_inputs(tmp_path_factory.mktemp("graph-receipt")))


@pytest.fixture
def attack_inputs(complete_population, inputs):
    return inputs


def _text_keyed_maps_remain_valid(inputs):
    # Decoded strings can collide, and the sampled token can add a 21st key.
    cases = _cases()
    for keys in (19, 21, 20, 1):
        top = {str(i): -float(i) for i in range(keys)}
        for arm in ("e1", "e2", "g"):
            directory = inputs[0] / arm
            for name in (arm, f"{arm}-r2"):
                path = directory / f"{name}.eq.summary.json"
                summary = json.loads(path.read_text())
                for case in cases:
                    raw = directory / f"{name}.eq.{case}.json"
                    record = json.loads(raw.read_text())
                    for choice in record["choices"]:
                        choice["logprobs"]["top_logprobs"] = [top] * len(choice["token_ids"])
                    summary[case]["digests"] = [_digest(c) for c in record["choices"]]
                    _write(raw, record)
                _write(path, summary)
        _valid(inputs)


def _pooled_outcomes_remain_valid(inputs):
    # Select repeated requests by their actual owner-defined signature, not names.
    groups = {}
    for case, spec in _cases().items():
        groups.setdefault(json.dumps(spec), []).append(case)
    source, target = next(names[:2] for names in groups.values() if len(names) >= 2)

    def replace(arm, case, choice=None):
        raw = inputs[0] / arm / f"{arm}.eq.{case}.json"
        record = json.loads(raw.read_text())
        if choice is not None:
            record["choices"][0] = choice
            _write(raw, record)
            path = inputs[0] / arm / f"{arm}.eq.summary.json"
            summary = json.loads(path.read_text())
            summary[case]["digests"] = [_digest(c) for c in record["choices"]]
            _write(path, summary)
        return copy.deepcopy(record["choices"][0])

    unique = replace("e1", source)
    unique["token_ids"][0] = 43
    replace("e1", source, unique)
    replace("g", target, unique)
    _valid(inputs)  # graph mixes e2 outcomes and a different-case e1 outcome
    for mutation in ("token", "logprob", "batch-signature"):
        bad = copy.deepcopy(unique)
        if mutation == "token":
            bad["token_ids"][0] = 44
        elif mutation == "logprob":
            bad["logprobs"]["top_logprobs"][0]["0"] = -0.125
        else:
            bad["prompt_token_ids"][0] = 12345
        replace("g", target, bad)
        _refused(inputs)  # complete populations do not waive arithmetic membership
    replace("g", target, unique)
    _valid(inputs)


def _refused(inputs, *, tensor_parallel_size=1, fabric="none", **roles):
    out = inputs[2]
    if out.exists():
        out.unlink()  # never mistake the preceding valid receipt for new output
    result, receipt = _produce(inputs, **roles)
    assert result.returncode != 0, "producer falsely attested equality:\n" + result.stdout
    if receipt is not None:
        assert receipt["verdict"] != "equal"
        assert gr.verify(receipt, _serve(receipt, tensor_parallel_size=tensor_parallel_size,
                                        fabric=fabric)) is not None


@pytest.mark.parametrize("attack", ["empty", "wrong-pid", "copied-rank", "marginals-only",
                                    "wrong-owner", "wrong-process", "bad-count"])
def test_producer_requires_rank_local_owner_replay(inputs, attack):
    for name in ("e1", "e2", "g"):
        directory = inputs[0] / name
        args = directory / f"engine-args-{name}.txt"
        args.write_text(args.read_text().replace("--tensor-parallel-size 1", "--tensor-parallel-size 2")
                        + "fabric_requested=socket\nfabric_observed=rank0:Using network Socket;"
                          "rank1:Using network Socket\n")
        (directory / f"{name}.dispatch.1.json").rename(directory / f"{name}.rank0.dispatch.1.json")
        _write(directory / f"{name}.rank1.dispatch.1.json", _dispatch(rank=1))
    directory = inputs[0] / "g"
    path = directory / "g.rank1.dispatch.1.json"
    record = _dispatch(rank=1)
    owners = record["owner_evidence"]
    first = owners["ModelCudaGraphManager@a"]
    owners["ModelCudaGraphManager@b"] = copy.deepcopy(first)
    _write(path, record)
    _valid(inputs, tensor_parallel_size=2, fabric="socket")
    if attack == "empty":
        record = {}
    elif attack == "wrong-pid":
        record["pid"] = 2
    elif attack == "copied-rank":
        record = json.loads((directory / "g.rank0.dispatch.1.json").read_text())
    elif attack == "marginals-only":
        del record["owner_evidence"]
    elif attack == "wrong-owner":
        first["replays"].clear()
    elif attack == "wrong-process":
        _write(directory / "g.rank1.dispatch.2.json", dict(record, pid=2))
        first["replays"].clear()
    else:
        first["replays"][0]["count"] = float("nan")
    _write(path, record)
    _refused(inputs, tensor_parallel_size=2, fabric="socket")


@pytest.mark.parametrize("arm, eager", [("g", 1), ("e1", 0)])
def test_producer_refuses_an_arm_with_the_wrong_execution_role(inputs, arm, eager):
    _valid(inputs)
    directory = inputs[0] / arm
    args = directory / f"engine-args-{arm}.txt"
    args.write_text(args.read_text().replace(f"eager={1 - eager}\n", f"eager={eager}\n"))
    if eager:
        _write(directory / f"{arm}.dispatch.1.json", _dispatch(pid=2))
    _refused(inputs)


def test_producer_refuses_the_previous_launchs_final_snapshot(inputs):
    _valid(inputs)
    graph = inputs[0] / "g"
    args = graph / "engine-args-g.txt"
    current = "b" * 32
    args.write_text(args.read_text().replace(f"dispatch_attempt={ATTEMPT}", f"dispatch_attempt={current}"))
    manifest = json.loads(inputs[1].read_text())
    manifest["g"]["dispatch_attempt"] = current
    _write(inputs[1], manifest)
    # The new worker reused the PID and did not publish a snapshot.
    _refused(inputs)


@pytest.mark.parametrize("job", [{}, {"flux_job_id": ""}, {"flux_job_id": "   "}, {"flux_job_id": None},
                                 {"flux_job_id": 7}])
@pytest.mark.parametrize("arm", ["e1", "g"])
def test_producer_requires_each_arm_to_name_its_flux_job(inputs, arm, job):
    _valid(inputs)
    manifest = json.loads(inputs[1].read_text())
    del manifest[arm]["flux_job_id"]
    manifest[arm].update(job)
    _write(inputs[1], manifest)
    _refused(inputs)


def test_producer_requires_case_files_in_the_measured_arms_directory(inputs):
    _valid(inputs)
    case = next(iter(_cases()))
    basename = f"g.eq.{case}.json"
    (inputs[0] / "g" / basename).rename(inputs[0] / "e1" / basename)
    _refused(inputs)


@pytest.mark.parametrize("basename", ["summary", "case"])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_producer_refuses_repeat_pass_aliases(inputs, basename, link):
    _valid(inputs)
    name = next(iter(_cases())) if basename == "case" else "summary"
    repeat = inputs[0] / "g" / f"g-r2.eq.{name}.json"
    repeat.unlink()
    first = f"g.eq.{name}.json"
    if link == "symbolic":
        repeat.symlink_to(first)
    else:
        repeat.hardlink_to(repeat.with_name(first))
    _refused(inputs)


@pytest.mark.parametrize("damage", ["conflicting-serve-args", "empty-rank0", "bare-rank0"])
def test_producer_validates_every_recorded_launch_command(inputs, damage):
    _valid(inputs)
    args = inputs[0] / "g" / "engine-args-g.txt"
    text = args.read_text()
    serve = next(line.removeprefix("serve_args=") for line in text.splitlines() if line.startswith("serve_args="))
    if damage == "conflicting-serve-args":
        text = text.replace(f"serve_args={serve}", f"serve_args={serve.replace('FULL_DECODE_ONLY', 'FULL')}")
        text += f"serve_rank0={serve}\n"
    elif damage == "empty-rank0":
        text += "serve_rank0=\n"
    else:
        text += "serve_rank0\n"
    args.write_text(text)
    _refused(inputs)


@pytest.mark.parametrize("damage", ["underscore-duplicate", "rank-option-fragment", "missing-server-command"])
def test_producer_requires_unambiguous_complete_rank_commands(inputs, damage):
    _valid(inputs)
    args = inputs[0] / "g" / "engine-args-g.txt"
    text = args.read_text()
    serve = next(line.removeprefix("serve_args=") for line in text.splitlines() if line.startswith("serve_args="))
    if damage == "underscore-duplicate":
        secondary = f"{serve} --max_num_seqs 4"
    else:
        _, flag, options = serve.partition("--tensor-parallel-size")
        secondary = flag + options
        if damage == "missing-server-command":
            secondary = f"launcher --model {shlex.quote(str(inputs[3]))} {secondary}"
    args.write_text(text + f"serve_rank1={secondary}\n")
    _refused(inputs)


@pytest.mark.parametrize("suffix", ["/", "/."])
def test_producer_refuses_trailing_components_on_vllm_executable(inputs, suffix):
    _valid(inputs)
    args = inputs[0] / "g" / "engine-args-g.txt"
    lines = args.read_text().splitlines()
    argv = shlex.split(next(line.removeprefix("serve_args=") for line in lines
                            if line.startswith("serve_args=")))
    argv[0] = "/opt/bin/vllm"
    lines.append(f"serve_rank1={shlex.join(argv)}")
    args.write_text("\n".join(lines) + "\n")
    _valid(inputs)
    argv[0] += suffix
    lines[-1] = f"serve_rank1={shlex.join(argv)}"
    args.write_text("\n".join(lines) + "\n")
    _refused(inputs)


@pytest.mark.parametrize("canonical, alias", [
    ("--max-num-seqs", "--max_num_seqs"),
    ("--tensor-parallel-size", "-tp"),
    ("--compilation-config", "-cc"),
    ("--speculative-config", "-sc"),
])
def test_producer_accepts_launch_option_aliases_without_changing_values(inputs, canonical, alias):
    baseline = _valid(inputs)
    serve_scope = dict(_serve(baseline), speculative_tokens=1)
    for arm in ("e1", "e2", "g"):
        args = inputs[0] / arm / f"engine-args-{arm}.txt"
        lines = args.read_text().splitlines()
        spec = json.dumps({"method": "mtp", "num_speculative_tokens": 1})
        argv = shlex.split(next(line.removeprefix("serve_args=") for line in lines
                                if line.startswith("serve_args=")))
        argv.extend(("--speculative-config", spec))
        lines = [line for line in lines if not line.startswith("serve_args=")]
        lines += [f"spec_json={spec}", f"serve_args={shlex.join(argv)}"]
        if arm == "g":
            primary = [alias if word == canonical else word for word in argv]
            lines.append(f"serve_rank0={shlex.join(primary)}")
        args.write_text("\n".join(lines) + "\n")
    result, receipt = _produce(inputs)
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt["arms"][0]["compilation_config"] == baseline["arms"][0]["compilation_config"]
    assert gr.verify(receipt, serve_scope) is None


@pytest.mark.parametrize("override", [
    "-tp 2", """-cc '{"mode":"NONE"}'""", "--compilation_config.cudagraph_mode=FULL",
    "--spec_tokens 1", "--max-num-seq 4", "--config launch.yaml",
    # Another model config than the hashed one, and compilation settings outside the config.
    "--hf-config-path /other", "--hf_config_path=/other", "--hf-config /other",
    """--hf-overrides '{"indexer_budget": 4096}'""", "--hf_overrides.indexer_budget=4096",
    "--cudagraph-capture-sizes 1 2", "--cudagraph_capture_sizes=1", "--max-cudagraph-capture-size 4",
    "--decode-cudagraph-capture-request-sizes 1", "--decode_cudagraph_capture_request_sizes.0=1",
    "--capture-sizes 1", "--capture_sizes=1",
    "--optimization-level 3", "--optimization_level=0", "-O3", "-O=1", "-O 2",
])
def test_producer_refuses_unverified_scope_overrides(inputs, override):
    _valid(inputs)
    args = inputs[0] / "g" / "engine-args-g.txt"
    text = args.read_text()
    serve = next(line.removeprefix("serve_args=") for line in text.splitlines() if line.startswith("serve_args="))
    args.write_text(text + f"serve_rank1={serve} {override}\n")
    _refused(inputs)


@pytest.mark.parametrize("field, original, changed", [
    ("--max-num-seqs", "8", "4"),
    ("--max-model-len", "8448", "4096"),
    ("--tensor-parallel-size", "1", "2"),
    ("--speculative-config", "", """'{"num_speculative_tokens": 1}'"""),
    ("serve", "", ""),
])
def test_producer_refuses_conflicting_launch_scope(inputs, field, original, changed):
    _valid(inputs)
    args = inputs[0] / "g" / "engine-args-g.txt"
    text = args.read_text()
    serve = next(line.removeprefix("serve_args=") for line in text.splitlines() if line.startswith("serve_args="))
    if field == "serve":
        secondary = serve.replace("vllm serve ", "vllm serve other-model ", 1)
    elif original:
        secondary = serve.replace(f"{field} {original}", f"{field} {changed}")
    else:
        secondary = f"{serve} {field} {changed}"
    args.write_text(text + f"serve_rank1={secondary}\n")
    _refused(inputs)


@pytest.mark.parametrize("damage", ["mismatch", "missing-record", "missing-flag"])
def test_producer_binds_compilation_config_to_launch_argv(inputs, damage):
    _valid(inputs)
    args = inputs[0] / "g" / "engine-args-g.txt"
    lines = args.read_text().splitlines()
    if damage == "mismatch":
        lines = ['compilation_json={"mode":"NONE"}' if line.startswith("compilation_json=") else line
                 for line in lines]
    elif damage == "missing-record":
        lines = [line for line in lines if not line.startswith("compilation_json=")]
    else:
        lines = [line.split(" --compilation-config ", 1)[0] if line.startswith("serve_args=") else line
                 for line in lines]
    args.write_text("\n".join(lines) + "\n")
    _refused(inputs)


def test_runner_exposes_its_population_without_startup_io(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("importing the equality runner performed startup IO")
    monkeypatch.setattr(sys, "argv", [str(RUNNER)])
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    try:
        namespace = runpy.run_path(str(RUNNER), run_name="_import_safety")
    except (IndexError, SystemExit) as exc:
        pytest.fail(f"runner consumes CLI arguments at import instead of exposing CASES: {exc}")
    assert namespace["CASES"]


@pytest.mark.parametrize("damage", [
    "positive-partial", "missing-case-file", "substituted-case", "duplicate-choice-index",
    "summary-batch", "summary-digest", "raw-prompt", "raw-generation-length",
    "self-consistent-wrong-geometry",
])
@pytest.mark.parametrize("role", ["g", "e1"])
def test_producer_requires_complete_consistent_population(attack_inputs, damage, role):
    if damage == "positive-partial" and role == "g":
        _text_keyed_maps_remain_valid(attack_inputs)
        _pooled_outcomes_remain_valid(attack_inputs)
    directory = attack_inputs[0] / role
    cases = _cases()
    for name in (role, f"{role}-r2"):
        path = directory / f"{name}.eq.summary.json"
        summary = json.loads(path.read_text())
        first = next(iter(cases))
        if damage == "positive-partial":
            for case in list(cases)[1:]:
                summary.pop(case)
                (directory / f"{name}.eq.{case}.json").unlink()
        elif damage == "missing-case-file":
            (directory / f"{name}.eq.{first}.json").unlink()
        elif damage == "substituted-case":
            summary["invented-case"] = summary.pop(first)
            (directory / f"{name}.eq.{first}.json").rename(
                directory / f"{name}.eq.invented-case.json")
        elif damage == "summary-batch":
            summary[first]["batch"] += 1
        elif damage == "summary-digest":
            summary[first]["digests"][0] = "0" * 64
        else:
            case = next(c for c, (specs, _) in cases.items() if len(specs) > 1)
            raw = directory / f"{name}.eq.{case}.json"
            record = json.loads(raw.read_text())
            if damage == "duplicate-choice-index":
                record["choices"][1]["index"] = record["choices"][0]["index"]
            elif damage == "raw-prompt":
                record["choices"][0]["prompt_token_ids"] = []
            elif damage == "self-consistent-wrong-geometry":
                record["choices"][0]["prompt_token_ids"].append(12345)
                summary[case]["lengths"][0] += 1
            else:
                record["choices"][0]["token_ids"].pop()
            _write(raw, record)
        _write(path, summary)
    if role == "g" and damage in {
        "raw-prompt", "raw-generation-length", "self-consistent-wrong-geometry"
    }:
        # Keep the membership predicate satisfied even for malformed geometry:
        # all runs share the corrupt raw input, but not the protocol population.
        case = next(c for c, (specs, _) in cases.items() if len(specs) > 1)
        for arm in ("e1", "e2"):
            for suffix in ("", "-r2"):
                (attack_inputs[0] / arm / f"{arm}{suffix}.eq.{case}.json").write_bytes(
                    (attack_inputs[0] / "g" / f"g{suffix}.eq.{case}.json").read_bytes())
                if damage == "self-consistent-wrong-geometry":
                    path = attack_inputs[0] / arm / f"{arm}{suffix}.eq.summary.json"
                    summary = json.loads(path.read_text())
                    summary[case]["lengths"][0] += 1
                    _write(path, summary)
    # A matching long screen cannot replace equality cases.
    for arm in ("e1", "e2", "g"):
        directory = attack_inputs[0] / arm
        _write(directory / f"{arm}-long.eq.summary.json", {
            "_admission": "paused", "screen": {"batch": 1}})
        _write(directory / f"{arm}-long.eq.screen.json", {"choices": [{
            "index": 0, "prompt_token_ids": [1] * 2100, "token_ids": [42],
            "logprobs": {"top_logprobs": [{"42": -0.5}]}}]})
    _refused(attack_inputs)


@pytest.mark.parametrize("top", [
    {}, {str(i): -float(i) for i in range(22)}, {"text": float("inf")},
    {"text": True}, [],
], ids=["empty", "oversized", "nonfinite", "boolean", "nonmap"])
def test_producer_requires_valid_matching_raw_logprobs(attack_inputs, top):
    # An invalid wire representation is not evidence even when every run agrees.
    # Recompute the digest to isolate raw validity from summary integrity.
    case = next(iter(_cases()))
    for arm in ("e1", "e2", "g"):
        directory = attack_inputs[0] / arm
        for name in (arm, f"{arm}-r2"):
            path = directory / f"{name}.eq.summary.json"
            summary = json.loads(path.read_text())
            raw = directory / f"{name}.eq.{case}.json"
            record = json.loads(raw.read_text())
            for choice in record["choices"]:
                choice["logprobs"]["top_logprobs"] = [top for _ in choice["token_ids"]]
            summary[case]["digests"] = [_digest(c) for c in record["choices"]]
            _write(raw, record)
            _write(path, summary)
    _refused(attack_inputs)


def test_producer_requires_both_eager_passes(attack_inputs):
    # Graph membership remains complete against e2. A missing eager pass still
    # invalidates the declared population; it must not be silently dropped.
    (attack_inputs[0] / "e1" / "e1-r2.eq.summary.json").unlink()
    _refused(attack_inputs)


@pytest.mark.parametrize("attack", ["overlap", "duplicate-eager", "duplicate-graph", "pass-alias"])
def test_producer_requires_independent_role_and_pass_names(attack_inputs, attack):
    if attack == "pass-alias":
        _arm(attack_inputs[0], attack_inputs[3], "g-r2", True)
        _refused(attack_inputs, eager="g-r2")
    else:
        roles = {"overlap": {"graph": "e1"},
                 "duplicate-eager": {"eager": "e1,e1,e2"},
                 "duplicate-graph": {"graph": "g,g"}}[attack]
        _refused(attack_inputs, **roles)


@pytest.mark.parametrize("reverse", [False, True])
def test_producer_refuses_conflicting_equality_basenames_in_either_order(attack_inputs, reverse):
    case = next(iter(_cases()))
    name = "g.eq.summary.json"
    genuine = json.loads((attack_inputs[0] / "g" / name).read_text())
    _write(attack_inputs[0] / "e2" / name, genuine)
    _valid(attack_inputs)  # byte-identical shared evidence is not a conflict
    forged = copy.deepcopy(genuine)
    forged[case]["digests"][0] = "0" * 64
    _write(attack_inputs[0] / "e1" / name, forged)
    _refused(attack_inputs, eager="e2,e1" if reverse else "e1,e2")


@pytest.mark.parametrize("attack", [
    "partial", "declared-total", "float-counters", "bool-counters", "duplicate-pass",
    "substituted-pass", "extra-pass", "eager-partial", "missing-eager",
    "overlap", "pass-alias", "duplicate-eager", "duplicate-graph", "declared-total-only",
    "eager-negative-members", "eager-excess-members", "eager-bool-members",
])
def test_verify_rejects_forged_population_and_independence_claims(attack):
    # Keep this public test node, but not its former producer dependency. A
    # producer that misses its failure bound must not mask verifier policy.
    positive = _verifier_receipt()
    assert gr.verify(positive, _serve(positive)) is None
    receipt = copy.deepcopy(positive)
    graph = receipt["arms"][0]
    passes = graph["passes"]
    if attack in {"partial", "declared-total", "bool-counters", "float-counters"}:
        counter = {"partial": 1, "declared-total": 1,
                   "bool-counters": True, "float-counters": float(passes[0]["choices"])}[attack]
        for p in passes:
            p.update(members=counter, choices=counter)
        if attack == "declared-total":
            receipt["equality_set"]["choices_per_pass"] = counter
    elif attack == "declared-total-only":
        receipt["equality_set"]["choices_per_pass"] = 1
    elif attack.startswith("eager-") and attack.endswith("-members"):
        p = receipt["eager_pool"][0]["passes"][0]
        p["members"] = {"eager-negative-members": -1,
                        "eager-excess-members": p["choices"] + 1,
                        "eager-bool-members": True}[attack]
    elif attack == "duplicate-pass":
        passes[1] = copy.deepcopy(passes[0])
    elif attack == "substituted-pass":
        passes[1]["name"] = "unrelated-pass"
    elif attack == "extra-pass":
        passes.append(copy.deepcopy(passes[1]))
    elif attack == "eager-partial":
        for p in receipt["eager_pool"][0]["passes"]:
            p.update(members=1, choices=1)
    elif attack == "missing-eager":
        receipt["eager_pool"] = []
    elif attack == "overlap":
        receipt["eager_pool"][0]["name"] = graph["name"]
        receipt["eager_pool"][0]["passes"] = copy.deepcopy(passes)
    elif attack == "pass-alias":
        receipt["eager_pool"][0]["name"] = passes[1]["name"]
        receipt["eager_pool"][0]["passes"] = [
            {"name": passes[1]["name"], "members": passes[0]["choices"], "choices": passes[0]["choices"]},
            {"name": passes[1]["name"] + "-r2", "members": passes[0]["choices"], "choices": passes[0]["choices"]}]
    elif attack == "duplicate-eager":
        receipt["eager_pool"].append(copy.deepcopy(receipt["eager_pool"][0]))
    else:
        receipt["arms"].append(copy.deepcopy(graph))
    # Do not let a stale verdict/attests explain the refusal: explicitly forge them.
    receipt["verdict"] = "equal"
    for arm in receipt["arms"]:
        arm["equal"] = True
        arm["replayed_everything"] = True
    receipt["attests"] = [gr.attestation(receipt, arm) for arm in receipt["arms"]]
    why = gr.verify(receipt, _serve(receipt))
    assert isinstance(why, str) and why, f"verify accepted forged {attack} receipt"
    if attack == "extra-pass":
        assert "malformed population for arm g" in why, why


@pytest.mark.parametrize("role", ["eager_pool", "arms"])
@pytest.mark.parametrize("field,other", [
    ("model_config_sha256", "e" * 64), ("fabric", "roce"), ("tessera_src_sha256", "f" * 64),
])
def test_arm_cannot_override_header_scope(role, field, other):
    receipt = _verifier_receipt()
    serve = _serve(receipt)
    arm = receipt[role][0]
    arm[field] = serve[field]
    assert gr.verify(receipt, serve) is None
    arm[field] = other
    why = gr.verify(receipt, serve)
    assert (gr.finish(receipt)["verdict"], why and field in why) == ("not_equal", True)


@pytest.mark.parametrize("block,key", [("model", "config_sha256"), ("runtime", "fabric")])
def test_v2_requires_model_and_fabric_at_finish_and_verify(block, key):
    receipt = _verifier_receipt()
    serve = _serve(receipt)
    assert gr.verify(receipt, serve) is None
    receipt[block][key] = None
    assert gr.finish(copy.deepcopy(receipt))["verdict"] == "not_equal"
    assert key in gr.verify(receipt, serve)
