"""Full-vocabulary KL and the eager capture boundary on a CPU."""
import hashlib
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tessera.rdna_regdirect_launch import RDNA_DENSE_BF16_PAIR, RDNA_ROUTED_BF16_PAIR
from tessera.serving.telemetry import emit_route
from tools.served_kl import full_vocab_kl_rows, summarize
from tools.tessera_served_kl import score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_analytic_kl():
    teacher = torch.tensor([[.75, .25]], dtype=torch.float64).log()
    student = torch.zeros_like(teacher)
    result = summarize([full_vocab_kl_rows(teacher, student, targets=[1])])
    assert result["kl_teacher_to_student"]["mean"] == pytest.approx(.75 * math.log(1.5) + .25 * math.log(.5))
    assert result["kl_student_to_teacher"]["mean"] == pytest.approx(.5 * math.log(4 / 3))
    assert result["ppl"] == pytest.approx(2)
    assert result["top1_agreement"] == 1
    identical = summarize([full_vocab_kl_rows(student.log_softmax(-1), student)])
    assert identical["kl_teacher_to_student"]["max"] == identical["kl_student_to_teacher"]["min"] == 0
    assert identical["top1_agreement"] == 1


class Engine(torch.nn.Module):
    """Exercise the model hook and return independent vLLM-shaped observations."""

    def __init__(self, fault):
        super().__init__()
        self.fault = fault
        self.projection_rows = []
        for name in ("linear", "experts"):
            layer = torch.nn.Module()
            layer.register_buffer("row_scale", torch.ones(1))
            layer.quant_method = SimpleNamespace(resident_tensors=lambda mod: [])
            self.add_module(name, layer)

    def generate(self, prompts, params, use_tqdm):
        for layer, kind, pair in ((self.linear, "dense", RDNA_DENSE_BF16_PAIR),
                                  (self.experts, "moe", RDNA_ROUTED_BF16_PAIR)):
            if self.fault == "missing route" and kind == "moe":
                continue
            if self.fault == "dense only":
                kind, pair = "dense", RDNA_DENSE_BF16_PAIR
            if self.fault == "non-RDNA pair" and kind == "dense":
                pair = ("other", "torch_window")
            emit_route(layer, kind=kind, policy="resident", symbol=pair[0], decoder=pair[1],
                       platform="gfx1201", state="fallback" if self.fault == "fallback" else "served")
        tokens = prompts[0]["prompt_token_ids"]
        if self.fault == "extra fallback":
            emit_route(self, kind="dense", policy="resident", symbol="other", state="fallback")
        self(input_ids=torch.tensor(tokens), positions=torch.arange(len(tokens)))
        token = int(self.fault == "argmax")
        served = 0 if self.fault == "anchor delta" else math.log([.75, .25][token])
        sample = SimpleNamespace(token_ids=[token], logprobs=[{token: SimpleNamespace(logprob=served)}])
        observed = .75 if self.fault == "prompt shift" else .25
        logps = [None, {1: SimpleNamespace(logprob=math.log(.5))}, {0: SimpleNamespace(logprob=math.log(observed))}]
        if self.fault == "float prompt":
            logps[1] = {1: math.log(.5)}
        elif self.fault == "prompt precision":
            logps[2][0].logprob += 2 ** -14
        elif self.fault == "short prompts":
            logps.pop()
        elif self.fault == "missing token":
            logps[2] = {1: SimpleNamespace(logprob=math.log(.75))}
        return [SimpleNamespace(outputs=[sample], prompt_logprobs=None if self.fault == "no prompts" else logps)]

    def forward(self, input_ids, positions):
        return positions[:, None]

    def compute_logits(self, hidden):
        self.projection_rows.append(hidden.shape[0])
        table = torch.tensor([[.5, .5], [.25, .75], [.75, .25]], dtype=torch.float64).log()
        if self.fault in ("student NaN", "student Inf"):
            table[0, 1] = float(self.fault.split()[1])
        if self.fault == "vocab":
            table = table[:, :1]
        return table[hidden[:, 0]]


def run_window(tmp_path, fault="", *, explicit=False, limit=1, engine=None):
    gate = tmp_path / "gate.safetensors"
    ids = torch.tensor([[0, 1, 0], [0, 1, 0]])
    save_file({"input_ids": ids[:, :2].contiguous() if fault == "gate shape" else ids}, str(gate))
    teacher = np.log(np.array([[.75, .25], [.5, .5]]))
    if fault in ("teacher NaN", "teacher Inf"):
        teacher[0, 0] = float(fault.split()[1])
    if fault == "normalization":
        teacher += .25
    if fault == "normalization precision":
        teacher += 2 ** -48
    if fault == "teacher dtype":
        teacher = teacher.astype("float32")
    if fault == "teacher rows":
        teacher = teacher[:1]
    records = []
    for name in ("first.npy", "other.npy"):
        path = tmp_path / name
        np.save(path, teacher if name == "first.npy" else teacher[::-1])
        record = {"path": name, "sha256": digest(path), "byte_count": path.stat().st_size}
        if explicit:
            record.update(shape=[2, 2], dtype="float64")
        records.append(record)
    if fault == "unscored window SHA":
        records[1]["sha256"] = "0" * 64
    if fault == "window bytes":
        records[1]["byte_count"] += 1
    manifest = tmp_path / "teacher_logits.json"
    header = ({"model": "bf16-teacher", "model_dtype": "bfloat16", "vocab_size": 2} if explicit
              else {"shape": [2, 2, 2], "stored_dtype": "float64"})
    manifest.write_text(json.dumps(dict(header, windows=records, model_sha256="1" * 64, gate_ids_sha256=digest(gate))))
    capture = {
        "model": "bf16-teacher", "model_sha256": "1" * 64, "engine": {"dtype": "bfloat16"},
        "teacher_logits_index_sha256": digest(manifest), "gate_ids_sha256": digest(gate)}
    if fault in ("teacher_logits_index_sha256", "gate_ids_sha256", "model_sha256"):
        capture[fault] = "0" * 64
    if fault == "teacher model dtype":
        capture["engine"]["dtype"] = "float16"
    (tmp_path / "teacher_receipt.json").write_text(json.dumps(capture))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    shards = ["a.safetensors", "b.safetensors"] if explicit else ["model.safetensors"]
    for i, name in enumerate(shards):
        save_file({str(i): torch.tensor([i])}, checkpoint / name)
    if explicit:
        (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {str(i): name for i, name in enumerate(shards)}}))
    (checkpoint / "config.json").write_text(json.dumps({"vocab_size": 3 if fault == "partial vocab" else 2}))
    entries = {"linear": {"resident_bytes_resident_mode": 4},
               "experts": {"structure": "routed_moe", "resident_bytes_resident_mode": 4}}
    if fault == "dense only":
        entries["experts"]["structure"] = "dense"
    if fault == "pricing":
        entries["linear"]["resident_bytes_resident_mode"] += 1
        entries["experts"]["resident_bytes_resident_mode"] -= 1
    (checkpoint / "tessera_serving_manifest.json").write_text(json.dumps({
        "modules": entries, "totals": {"resident_mode_bytes": 9 if fault == "total" else 8}}))
    args = SimpleNamespace(checkpoint=checkpoint, gate_ids=gate, teacher_manifest=manifest, max_windows=limit,
                           out=tmp_path / "out.json", mode="graph" if fault == "mode" else "eager", platform="gfx1201",
                           gate_ids_sha256="0" * 64 if fault == "gate SHA" else None)
    if engine is None:
        engine = Engine(fault)
    runtime = {"device": "synthetic", "platform": "gfx1151" if fault == "platform" else args.platform, "image": "fixture",
               "image_declaration": {"requested": "fixture"}, "tessera_commit": "2" * 40,
               "versions": {"vllm": "fixture", "torch": torch.__version__}}
    score(args, engine, engine, SimpleNamespace(), runtime)
    return json.loads(args.out.read_bytes())


@pytest.mark.parametrize("explicit", [False, True])
def test_receipt(tmp_path, explicit):
    receipt = run_window(tmp_path, explicit=explicit)
    assert receipt["status"] == "pass" and receipt["schema"] == "tessera.served-kl/1"
    assert receipt["gate_ids"]["scored_positions"] == receipt["positions"] == 2
    assert receipt["teacher"]["model"] == "bf16-teacher"
    names = ("a.safetensors", "b.safetensors") if explicit else ("model.safetensors",)
    assert receipt["checkpoint"]["weight_shards"] == {n: digest(tmp_path / "checkpoint" / n) for n in names}
    assert len(receipt["teacher"]["windows"]) == 2
    assert receipt["ppl"] == pytest.approx(math.sqrt(8))
    assert receipt["top1_agreement"] == .5
    low = .75 * math.log(1.5) + .25 * math.log(.5)
    high = .5 * math.log(4 / 3)
    assert receipt["kl_teacher_to_student"] == pytest.approx({
        "min": low, "max": high, "mean": (low + high) / 2,
        "p95": low + .95 * (high - low), "p99": low + .99 * (high - low)})
    window, = receipt["per_window"]
    assert window["kl_teacher_to_student"] == receipt["kl_teacher_to_student"]
    anchor, = receipt["anchors"]
    assert anchor["token"] == 0 and anchor["position"] == 2 and anchor["ok"]
    assert anchor["argmax_agrees"] and anchor["abs_delta"] < anchor["tolerance"]
    assert window["prompt_logprobs"]["verified_positions"] == 2
    assert receipt["routes"]["fallback_count"] == 0
    assert receipt["routes"]["routed_moe"]["symbols"] == [RDNA_ROUTED_BF16_PAIR[0]]
    assert receipt["pricing_audit"]["total_served_bytes"] == 8


def test_projection_shape(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.tessera_served_kl.CHUNK_ROWS", 1)
    engine = Engine("")
    run_window(tmp_path, engine=engine)
    assert engine.projection_rows == [2, 1]


def test_all_windows(tmp_path):
    receipt = run_window(tmp_path, "float prompt", limit=None)
    assert receipt["gate_ids"]["scored_windows"] == len(receipt["anchors"]) == 2
    assert receipt["positions"] == 4
    first, second = receipt["per_window"]
    assert second["kl_teacher_to_student"]["mean"] == pytest.approx(.25 * math.log(3))
    assert receipt["kl_teacher_to_student"]["mean"] == pytest.approx(
        (first["kl_teacher_to_student"]["mean"] + .25 * math.log(3)) / 2)
    assert receipt["scored_row_prompt_logprobs_verified"] is True
    assert all(w["prompt_logprobs"]["verified_positions"] == 2 for w in (first, second))


@pytest.mark.parametrize(("fault", "message"), [
    ("student NaN", "nonfinite or non-float student logits"), ("student Inf", "nonfinite or non-float student logits"),
    ("teacher NaN", "nonfinite teacher logp"), ("teacher Inf", "nonfinite teacher logp"),
    ("normalization", "teacher logp normalization"),
    ("normalization precision", "teacher logp normalization"),
    ("teacher dtype", "{root}/first\\.npy: dtype"), ("teacher rows", "{root}/first\\.npy: shape"),
    ("vocab", "student logits shape differs from teacher"), ("gate shape", "gate_ids shape"),
    ("gate SHA", "gate_ids sha256"), ("unscored window SHA", "{root}/other\\.npy: sha256"),
    ("window bytes", "{root}/other\\.npy: byte_count"), ("partial vocab", "checkpoint and teacher vocab_size differ"),
    ("teacher model dtype", "BF16 teacher model and dtype"),
    *((key, f"teacher receipt identity: {key}") for key in ("teacher_logits_index_sha256", "model_sha256", "gate_ids_sha256")),
    ("argmax", r"sampler anchor at 2: delta=[0-9.e+-]+, argmax_agrees=False"),
    ("anchor delta", r"sampler anchor at 2: delta=[0-9.e+-]+, argmax_agrees=True"),
    ("prompt shift", r"prompt_logprobs at 2: delta=[0-9.e+-]+"),
    ("prompt precision", r"prompt_logprobs at 2: delta=[0-9.e+-]+"),
    ("no prompts", "prompt_logprobs missing"), ("short prompts", "prompt_logprobs shape"),
    ("missing token", "prompt_logprobs missing token at 2"), ("extra fallback", "observed route outside priced modules"),
    ("fallback", "route state for linear: fallback"), ("missing route", r"missing route for experts \(routed_moe\)"),
    ("non-RDNA pair", r"non-RDNA route for linear: \('other', 'torch_window'\)"),
    ("dense only", "missing dense or routed_moe route"), ("pricing", "pricing linear: served 4, priced 5"),
    ("total", "pricing manifest total 9, served 8"), ("platform", "device platform gfx1151, expected gfx1201"),
    ("mode", "execution_mode graph, expected eager"),
])
def test_refuses_receipt(tmp_path, fault, message):
    with pytest.raises(ValueError, match="^" + message.format(root=re.escape(str(tmp_path))) + "$"):
        run_window(tmp_path, fault)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("limit", [-1, 0, 3])
def test_window_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="^max_windows outside gate corpus$"):
        run_window(tmp_path, limit=limit)
    assert not (tmp_path / "out.json").exists()
