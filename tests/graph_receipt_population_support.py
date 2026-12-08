"""Shared fixtures for graph receipt population tests."""
from __future__ import annotations
import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import tempfile
import pytest
from tessera import graph_receipt as gr
ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "experiments/glm53_508_graph_qual/equal-508.py"
PRODUCER = ROOT / "experiments/graph_attest_702/receipt.py"
IMAGE = "example.invalid/fixture/vllm@sha256:" + "a" * 64
CC = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}
ATTEMPT = "a" * 32


def _cases():
    # Permit measuring the unfixed producer without importing the unsafe runner.
    # Only a top-level literal definition qualifies, never its long-screen branch.
    for node in ast.parse(RUNNER.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "CASES" for t in node.targets
        ) and isinstance(node.value, ast.Dict):
            return ast.literal_eval(node.value)
    return runpy.run_path(str(RUNNER), run_name="_population_fixture")["CASES"]


def _write(path, value):
    path.write_text(json.dumps(value))


def _dispatch(pid=1, *, rank=0):
    desc = dict(mode="FULL", tokens=1, num_reqs=1, max_seq_len=None,
                uniform_token_count=1, max_query_len=None, num_active_loras=0, num_ubatches=1)
    return {
        "pid": pid, "rank": rank, "final": True, "attempt": ATTEMPT,
        "captured": {"ModelCudaGraphManager@a": [1]},
        "counts": {"ModelCudaGraphManager|FULL|tokens=1|reqs=1": 1},
        "owner_evidence": {"ModelCudaGraphManager@a": dict(
            capture_complete=True, capture_error=None, captured=[desc],
            replays=[dict(desc, count=1)], replay_failures=[])},
    }


def _digest(choice):
    h = hashlib.sha256()
    h.update(json.dumps(choice["token_ids"]).encode())
    h.update(json.dumps(choice["logprobs"]["top_logprobs"], sort_keys=True).encode())
    return h.hexdigest()


def _pass(directory, name):
    summary = {"_admission": "paused"}
    for case, (specs, tokens) in _cases().items():
        choices = []
        for index, (length, offset) in enumerate(specs):
            choices.append({
                "index": index, "prompt_token_ids": list(range(offset, offset + length)),
                "token_ids": [42] * tokens,
                "logprobs": {"token_logprobs": [-0.5] * tokens,
                             "top_logprobs": [{"0": -0.0}] * tokens},
            })
        _write(directory / f"{name}.eq.{case}.json", {"choices": choices})
        summary[case] = {"batch": len(specs), "lengths": [n for n, _ in specs],
                         "max_tokens": tokens, "digests": [_digest(c) for c in choices],
                         "elapsed_s": 0.1, "steps": {}}
    _write(directory / f"{name}.eq.summary.json", summary)


def _arm(receipts, model, name, eager):
    directory = receipts / name
    directory.mkdir()
    args = {
        "host": "cpu-fixture", "model": str(model), "image": IMAGE,
        "src_sha256": "b" * 64, "hooks_sha256": "c" * 64,
        "equal_script_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "eager": "1" if eager else "0", "kernel_json": "{}",
        "dispatch_attempt": ATTEMPT,
        "compilation_json": "null" if eager else json.dumps(CC),
        "serve_args": shlex.join(["vllm", "serve", str(model), "--tensor-parallel-size", "1",
                                  "--max-model-len", "8448", "--max-num-seqs", "8"]
                                 + (["--enforce-eager"] if eager else
                                    ["--compilation-config", json.dumps(CC)])),
    }
    (directory / f"engine-args-{name}.txt").write_text(
        "".join(f"{k}={v}\n" for k, v in args.items()))
    (directory / f"{name}.engine.log").write_text(
        f"Initializing a V1 LLM engine (v0.fixture) with config: enforce_eager={bool(eager)}\n")
    _write(directory / f"{name}.dispatch.1.json", _dispatch())
    for p in (name, f"{name}-r2"):
        _pass(directory, p)


def _new_inputs(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    _write(model / "config.json", {"index_topk": 2048})
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    for name in ("e1", "e2", "g"):
        _arm(receipts, model, name, name != "g")
    manifest = tmp_path / "manifest.json"
    _write(manifest, {n: {"flux_job_id": "fixture-" + n, "dispatch_attempt": ATTEMPT}
                      for n in ("e1", "e2", "g")})
    return receipts, manifest, tmp_path / "receipt.json", model


@pytest.fixture
def inputs(tmp_path):
    return _new_inputs(tmp_path)


def _produce(inputs, eager="e1,e2", graph="g"):
    receipts, manifest, out, _ = inputs
    # The producer uses tempfile.mkdtemp for its flattened evidence. Own that
    # scratch under this test, including on refusal/timeout, rather than leaking
    # it into the host's temp directory. Native threads stay bounded under xdist.
    with tempfile.TemporaryDirectory(prefix="producer-", dir=out.parent) as scratch:
        env = {**os.environ, "TMPDIR": scratch, "TMP": scratch, "TEMP": scratch,
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        result = subprocess.run([sys.executable, str(PRODUCER), str(receipts), str(manifest),
                                 str(out), "--eager", eager, "--graph", graph],
                                text=True, capture_output=True, env=env, timeout=300)
    # The timeout is only a generous failure bound, never a timing expectation.
    receipt = json.loads(out.read_text()) if out.exists() else None
    return result, receipt


def _serve(receipt, *, tensor_parallel_size=1, fabric="none"):
    return {"image": IMAGE, "model_config_sha256": receipt["model"]["config_sha256"],
            "tessera_src_sha256": "b" * 64, "compilation_config": CC,
            "speculative_tokens": 0, "max_model_len": 8448, "max_num_seqs": 8,
            "tensor_parallel_size": tensor_parallel_size, "fabric": fabric}


def _valid(inputs, **scope):
    result, receipt = _produce(inputs)
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt["verdict"] == "equal"
    assert {arm['name']: (arm['arm_schema'], arm['flux_job_id'])
            for arm in [*receipt['eager_pool'], *receipt['arms']]} == {
        name: ('tessera.graph_arm.v2', 'fixture-' + name) for name in ('e1', 'e2', 'g')}
    assert all(arm["enforce_eager"] is True for arm in receipt["eager_pool"])
    assert all(arm["enforce_eager"] is False for arm in receipt["arms"])
    assert gr.verify(receipt, _serve(receipt, **scope)) is None
    expected = sum(len(specs) for specs, _ in _cases().values())
    assert receipt["equality_set"]["choices_per_pass"] == expected
    assert all(p["choices"] == expected for a in receipt["arms"] for p in a["passes"])
    return receipt


def _verifier_receipt():
    """An independent protocol positive, not producer output or finish's result.

    Only the runner owns the roster; don't copy the verifier's counter constant.
    No paths, timestamps, random state or producer imports enter this receipt.
    """
    total = sum(len(specs) for specs, _ in _cases().values())

    def passes(name):
        return [{"name": p, "members": total, "choices": total}
                for p in (name, f"{name}-r2")]

    serve = {
        "image": IMAGE, "model_config_sha256": "d" * 64,
        "tessera_src_sha256": "b" * 64,
        "compilation_config": dict(CC), "speculative_tokens": 0,
        "max_model_len": 8448, "max_num_seqs": 8,
        "tensor_parallel_size": 1, "fabric": "none",
    }
    arm = {
        "name": "g", "execution": "graph", "dispatch_attempt": ATTEMPT,
        "passes": passes("g"), "equal": True,
        "replayed_everything": True,
        "compilation_config": dict(CC), "speculative_tokens": 0,
        "max_model_len": 8448, "max_num_seqs": 8, "tensor_parallel_size": 1,
        "image": IMAGE, "src_sha256": serve["tessera_src_sha256"],
        "graph": {
            "processes": [dict(_dispatch(), emitter_rank=0)],
            "managers": {"ModelCudaGraphManager@a": {
                "captured_sizes": [1], "replayed_sizes": {"1": 1}}},
            "classes": {"captured": {}, "replays": {}},
        },
    }
    return {
        "schema": "tessera.graph_equals_eager.v2", "verdict": "equal",
        "runtime": {"image": IMAGE, "fabric": "none"},
        "model": {"config_sha256": serve["model_config_sha256"]},
        "tessera": {"src_sha256": serve["tessera_src_sha256"]},
        "equality_set": {"choices_per_pass": total},
        "eager_pool": [{"name": name, "execution": "eager", "passes": passes(name),
                        "image": IMAGE, "src_sha256": serve["tessera_src_sha256"],
                        **{f: serve[f] for f in gr.SHARED_ARM_SCOPE}} for name in ("e1", "e2")],
        "arms": [arm],
        "attests": [{**serve, "execution_mode": "compiled", "arm": "g"}],
    }
