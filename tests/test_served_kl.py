"""Full-vocabulary KL and the eager capture boundary on a CPU."""
import hashlib
import json
import math
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tessera.metadata import (BF16_ACTIVATION_CONTRACT, FP8_T1_UNFLOORED, FP8_T2, NVFP4_ACTIVATION_CONTRACT,
                              route_family_for_grid)
from tessera.rdna_regdirect_launch import (RDNA_DENSE_BF16_PAIR, RDNA_REGDIRECT_PAIRS, RDNA_REGDIRECT_PLATFORMS,
                                           RDNA_ROUTED_BF16_PAIR, gather_pair)
from tessera.serving.dispatch_spec import MOE_GEMM_SYMBOL, ROUTE_LAUNCHES, routed_class_launch_pair
from tessera.serving.rdna_target import rdna_launch_pair
from tessera.serving.scheme import FUSED_WINDOW_DENSE_SYMBOL
from tessera.serving.storage import storage_identity
from tessera.serving.telemetry import (DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16, DECODER_TORCH_STOCK,
                                       DECODER_TORCH_WINDOW, emit_route)
from tools.served_kl import LOGIT_SCHEMA, WINDOW_STORAGE, full_vocab_kl_rows, load_corpus, load_window, summarize
from tools.tessera_served_kl import main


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

    def __init__(self, fault, platform="gfx1201", pairs=(RDNA_DENSE_BF16_PAIR, RDNA_ROUTED_BF16_PAIR)):
        super().__init__()
        self.fault, self.platform, self.pairs = fault, platform, pairs
        self.projection_rows = []
        for name in ("linear", "experts"):
            layer = torch.nn.Module()
            layer.register_buffer("row_scale", torch.ones(1))
            layer.quant_method = SimpleNamespace(resident_tensors=lambda mod: [])
            self.add_module(name, layer)

    def generate(self, prompts, params, use_tqdm):
        assert params.prompt_logprobs == 1
        for layer, kind, pair in ((self.linear, "dense", self.pairs[0]), (self.experts, "moe", self.pairs[1])):
            if self.fault == "missing route" and kind == "moe":
                continue
            if self.fault == "dense only":
                kind, pair = "dense", self.pairs[0]
            if self.fault == "non-RDNA pair" and kind == "dense":
                pair = ("other", "torch_window")
            if kind == "dense":
                emit_route(layer, kind=kind, policy="TESSERA_BF16:resident", contract=BF16_ACTIVATION_CONTRACT,
                           tile_m=None if self.fault == "invalid event" else 0,
                           symbol="other" if self.fault == "overwritten pair" else pair[0], decoder=pair[1],
                           platform="gfx1151" if self.fault == "overwritten platform" else self.platform,
                           state="fallback" if self.fault == "overwritten fallback" else "served")
            emit_route(layer, kind=kind, policy="TESSERA_BF16:resident", contract=BF16_ACTIVATION_CONTRACT,
                       symbol=pair[0], decoder=pair[1],
                       platform=self.platform, state="fallback" if self.fault == "fallback" else "served")
        tokens = prompts[0]["prompt_token_ids"]
        if self.fault == "extra fallback":
            emit_route(self, kind="dense", policy="resident", symbol="other", state="fallback")
        positions = torch.arange(len(tokens))
        if self.fault == "multiple captures":
            self(input_ids=torch.tensor(tokens), positions=positions)
        self(input_ids=torch.tensor(tokens), positions=positions.flip(0) if self.fault == "wrong positions" else positions)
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
        if self.fault == "projection fallback":
            emit_route(self.linear, kind="dense", policy="resident", symbol="other", platform=self.platform,
                       state="fallback")
        table = torch.tensor([[.5, .5], [.25, .75], [.75, .25]], dtype=torch.float64).log()
        if self.fault in ("student NaN", "student Inf"):
            table[0, 1] = float(self.fault.split()[1])
        if self.fault == "vocab":
            table = table[:, :1]
        return table[hidden[:, 0]]


def write_schemes(checkpoint, fault):
    entries = {"linear": {"resident_bytes_resident_mode": 4},
               "experts": {"structure": "routed_moe", "resident_bytes_resident_mode": 4}}
    if fault == "dense only":
        entries["experts"]["structure"] = "dense"
    groups = {}
    for name, spec in entries.items():
        spec.update(family="TESSERA_BF16", activation_contract=BF16_ACTIVATION_CONTRACT)
        groups[name] = dict(targets=[name], scheme=spec.copy())
    if fault == "scheme":
        groups["linear"]["scheme"].update(family="TESSERA_FP8", activation_contract=FP8_T2)
    (checkpoint / "config.json").write_text(json.dumps({"vocab_size": 3 if fault == "partial vocab" else 2,
                                                       "quantization_config": {"config_groups": groups}}))
    if fault == "pricing":
        entries["linear"]["resident_bytes_resident_mode"] += 1
        entries["experts"]["resident_bytes_resident_mode"] -= 1
    (checkpoint / "tessera_serving_manifest.json").write_text(json.dumps({
        "modules": entries, "totals": {"resident_mode_bytes": 9 if fault == "total" else 8}}))


def run_window(tmp_path, fault="", *, explicit=False, limit=1, engine=None, platform="gfx1201", pairs=None,
               probed=None, compact=False):
    """Score one synthetic window; ``probed`` is the device platform when it differs from ``--platform``."""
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
    if compact:
        teacher = teacher.astype("<f4")
    records = []
    for name in ("first.npy", "other.npy"):
        path = tmp_path / name
        np.save(path, teacher if name == "first.npy" else teacher[::-1])
        record = {"path": name, "sha256": digest(path), "byte_count": path.stat().st_size}
        if explicit:
            record.update(shape=[2, 2], dtype="float64")
        if compact:
            record.update(dtype="float32")
        records.append(record)
    if fault == "unscored window SHA":
        records[1]["sha256"] = "0" * 64
    if fault == "window bytes":
        records[1]["byte_count"] += 1
    manifest = tmp_path / "teacher_logits.json"
    header = ({"model": "bf16-teacher", "model_dtype": "bfloat16", "vocab_size": 2} if explicit
              else {"shape": [2, 2, 2], "stored_dtype": "float64"})
    header.update(windows=records, model_sha256="1" * 64, gate_ids_sha256=digest(gate))
    if compact:
        header.update(schema=LOGIT_SCHEMA, stored_dtype="float32")
    if fault == "partial dtype":
        header["model_dtype"] = "float16"
    elif fault == "partial bfloat16":
        header["model_dtype"] = "bfloat16"
        del header["gate_ids_sha256"]
        del header["model_sha256"]
    elif fault == "partial model":
        header["model"] = "other-teacher"
    elif fault == "null model float16":
        header["model"] = None
        header["model_dtype"] = "float16"
    elif fault.startswith("omit "):
        del header[fault.split()[1]]
    elif fault.startswith(("empty ", "malformed ")):
        header[fault.split()[1]] = "" if fault.startswith("empty ") else "x" * 64
    manifest.write_text(json.dumps(header))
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
    if not explicit and fault in ("unindexed extra", "mutate extra.safetensors"):
        shards = ["model.safetensors", "extra.safetensors"]
    for i, name in enumerate(shards):
        save_file({str(i): torch.tensor([i])}, checkpoint / name)
    if fault == "symlink shard":
        (checkpoint / "model.safetensors").unlink()
        (checkpoint / "model.safetensors").symlink_to(tmp_path / "external.safetensors")
    if explicit:
        if fault == "invalid shard":
            shards[0] = "../escape.safetensors"
        if fault == "absolute shard":
            shards[0] = str(checkpoint / shards[0])
        if fault == "missing shard":
            shards[0] = "absent.safetensors"
        (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {str(i): name for i, name in enumerate(shards)}}))
    write_schemes(checkpoint, fault)
    args = SimpleNamespace(checkpoint=checkpoint, gate_ids=gate, teacher_manifest=manifest, max_windows=limit,
                           out=tmp_path / "out.json", mode="graph" if fault == "mode" else "eager", platform=platform,
                           gate_ids_sha256="0" * 64 if fault == "gate SHA" else digest(gate),
                           tessera_commit="2" * 40, max_model_len=3, gpu_memory_utilization=.7)
    if engine is None:
        engine = Engine(fault, platform, *([pairs] if pairs else []))

    def load_engine(model, **kwargs):
        assert model == str(checkpoint.resolve(strict=True))
        if fault.startswith("mutate "):
            name = fault.split()[1]
            path = checkpoint / name
            # Whitespace preserves JSON semantics but changes the exact file digest.
            path.write_bytes(path.read_bytes() + b" ")
        if fault == "add extra shard":
            save_file({"1": torch.tensor([1])}, checkpoint / "extra.safetensors")
        if fault == "restore shard replace":
            path = checkpoint / shards[0]
            original = path.read_bytes()
            staged = tmp_path / "staged.safetensors"
            save_file({"0": torch.tensor([2])}, staged)
            os.replace(staged, path)
            staged.write_bytes(original)
            os.replace(staged, path)
        if fault == "restore shard in place":
            path = checkpoint / shards[0]
            original = path.read_bytes()
            before_stat = path.stat()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            path.write_bytes(original)
            os.utime(path, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns + 1))
        if fault == "replace shard":
            (checkpoint / shards[0]).rename(checkpoint / "new.safetensors")
            (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"0": "new.safetensors", "1": shards[1]}}))
        runner = SimpleNamespace(model=engine)
        driver = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        return SimpleNamespace(generate=engine.generate,
                               llm_engine=SimpleNamespace(model_executor=SimpleNamespace(driver_worker=driver)))

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=load_engine, SamplingParams=SimpleNamespace,
                                                           __version__="fixture"))
        patch.setattr("argparse.ArgumentParser.parse_args", lambda self: args)
        patch.setattr("tessera.serving.register", lambda: None)
        patch.setattr("tools.tessera_served_kl.declared_reference", lambda _: {"image": "fixture", "record": {}})
        probed = "gfx1151" if fault == "platform" else probed or platform
        if probed.startswith("gfx"):
            device, versions = SimpleNamespace(name="synthetic", gcnArchName=probed), {"hip": "6.4.0", "cuda": None}
        else:
            # A CUDA torch answers gcnArchName with the device name; only the capability is a platform.
            capability = int(probed[3:-1]), int(probed[-1])
            device = SimpleNamespace(name="NVIDIA GB10", gcnArchName="NVIDIA GB10", major=capability[0],
                                     minor=capability[1])
            versions = {"hip": None, "cuda": "13.0"}
            patch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
        for key, value in versions.items():
            patch.setattr(torch.version, key, value)
        patch.setattr(torch.cuda, "get_device_properties", lambda _: device)
        patch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        patch.setenv("TESSERA_SERVE_MODE", "resident")
        main()
    return json.loads(args.out.read_bytes())


@pytest.mark.parametrize("compact", [False, True], ids=["fp64-logp", "compact-fp32"])
@pytest.mark.parametrize("explicit", [False, True])
def test_receipt(tmp_path, explicit, compact):
    receipt = run_window(tmp_path, explicit=explicit, compact=compact)
    assert receipt["teacher"]["stored_dtype"] == ("float32" if compact else "float64")
    assert {w["dtype"] for w in receipt["teacher"]["windows"]} == {receipt["teacher"]["stored_dtype"]}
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


def test_unindexed_extra_shard(tmp_path):
    receipt = run_window(tmp_path, "unindexed extra")
    assert receipt["checkpoint"]["weight_shards"] == {
        n: digest(tmp_path / "checkpoint" / n) for n in ("extra.safetensors", "model.safetensors")}


def test_projection_shape(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.tessera_served_kl.CHUNK_ROWS", 1)
    engine = Engine("")
    run_window(tmp_path, engine=engine)
    assert engine.projection_rows == [2, 1]


def test_all_windows(tmp_path):
    receipt = run_window(tmp_path, "float prompt", limit=None)
    assert receipt["gate_ids"]["scored_windows"] == len(receipt["anchors"]) == 2
    assert receipt["positions"] == 4
    routes = receipt["routes"]
    assert routes["dispatch_count"] == 6
    assert routes["dense"]["module_dispatches"] == {"linear": 4}
    assert routes["routed_moe"]["module_dispatches"] == {"experts": 2}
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
    ("scheme", "scheme differs from priced module linear"),
    ("dense only", "missing dense or routed_moe route"), ("pricing", "pricing linear: served 4, priced 5"),
    ("total", "pricing manifest total 9, served 8"), ("platform", "device platform gfx1151, expected gfx1201"),
    ("mode", "execution_mode graph, expected eager"),
    ("multiple captures", "expected one held-out prefill forward"),
    ("wrong positions", "held-out prefill token or position mismatch"),
    ("overwritten fallback", "route state for linear: fallback"),
    ("projection fallback", "route state for linear: fallback"),
    ("invalid event", "incomplete route for linear"),
    ("overwritten pair", rf"non-RDNA route for linear: {re.escape(str(('other', RDNA_DENSE_BF16_PAIR[1])))}"),
    ("overwritten platform", "route platform for linear: gfx1151, expected gfx1201"),
    ("mutate extra.safetensors", "checkpoint changed across model load: extra.safetensors"),
    ("add extra shard", "checkpoint changed across model load: weight shard list"),
    ("restore shard replace", "checkpoint changed across model load: checkpoint"),
    ("restore shard in place", "checkpoint changed across model load: model.safetensors"),
    ("partial dtype", "teacher manifest: partial model metadata"),
    ("partial bfloat16", "teacher manifest: partial model metadata"),
    ("partial model", "teacher manifest: partial model metadata"),
    ("null model float16", "BF16 teacher model and dtype"),
])
def test_refuses_receipt(tmp_path, fault, message):
    with pytest.raises(ValueError, match="^" + message.format(root=re.escape(str(tmp_path))) + "$"):
        run_window(tmp_path, fault)
    assert not (tmp_path / "out.json").exists()


def compact_window(tmp_path, dtype, *, schema=LOGIT_SCHEMA, record_dtype=None, storage=None, fill=None):
    """Write one PrismaQuant teacher window of raw head logits and read it back."""
    gate = tmp_path / "gate.safetensors"
    save_file({"input_ids": torch.tensor([[0, 1, 0]])}, str(gate))
    logits = (torch.randn(2, 5, generator=torch.Generator().manual_seed(6186)) * 8).to(getattr(torch, dtype))
    if fill is not None:
        logits[0, 0] = fill
    raw = logits.view(torch.int16).numpy().view("<u2") if dtype == "bfloat16" else logits.numpy()
    path = tmp_path / "w.npy"
    np.save(path, raw.astype(storage or WINDOW_STORAGE[dtype]))
    record = {"path": "w.npy", "sha256": digest(path), "byte_count": path.stat().st_size, "shape": [2, 5],
              "dtype": record_dtype or dtype}
    header = {"model": "bf16-teacher", "model_dtype": "bfloat16", "vocab_size": 5, "shape": [1, 2, 5],
              "stored_dtype": dtype, "windows": [record], "model_sha256": "1" * 64, "gate_ids_sha256": digest(gate)}
    if schema is not None:
        header["schema"] = schema
    manifest = tmp_path / "teacher_logits.json"
    manifest.write_text(json.dumps(header))
    _, _, teacher, records = load_corpus(manifest, gate)
    return logits, teacher, *load_window(tmp_path, records[0], (2, 5))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_compact_window_is_fp64_logp_of_its_logits(tmp_path, dtype):
    logits, teacher, window, identity = compact_window(tmp_path, dtype)
    logp = logits.double().log_softmax(-1)
    assert window.dtype == torch.float64 and torch.equal(window, logp)
    student = torch.randn(2, 5, generator=torch.Generator().manual_seed(2))
    assert full_vocab_kl_rows(window, student, targets=[1, 0]) == full_vocab_kl_rows(logp, student, targets=[1, 0])
    assert teacher["stored_dtype"] == identity["dtype"] == dtype and identity["shape"] == [2, 5]


@pytest.mark.parametrize(("dtype", "change", "message"), [
    ("float64", {}, "teacher schema or stored_dtype"),
    ("bfloat16", {"schema": None}, "teacher schema or stored_dtype"),
    ("float32", {"schema": "prismaquant.pact_teacher_logits.v3"}, "teacher schema or stored_dtype"),
    ("float64", {"schema": "prismaquant.pact_teacher_logits.v3"}, "teacher schema or stored_dtype"),
    ("bfloat16", {"record_dtype": "float16"}, "teacher window dtype differs from stored_dtype"),
    ("bfloat16", {"storage": ">u2"}, "{root}/w\\.npy: dtype"),
    ("bfloat16", {"storage": "<f4"}, "{root}/w\\.npy: dtype"),
    ("float16", {"fill": float("nan")}, "{root}/w\\.npy: nonfinite teacher logits"),
    ("bfloat16", {"fill": float("inf")}, "{root}/w\\.npy: nonfinite teacher logits"),
])
def test_compact_window_refusals(tmp_path, dtype, change, message):
    with pytest.raises(ValueError, match="^" + message.format(root=re.escape(str(tmp_path))) + "$"):
        compact_window(tmp_path, dtype, **change)


@pytest.mark.parametrize("limit", [-1, 0, 3])
def test_window_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="^max_windows outside gate corpus$"):
        run_window(tmp_path, limit=limit)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize(("fault", "message"), [
    *((f"{change} {key}", f"teacher manifest: invalid {key}")
      for key in ("gate_ids_sha256", "model_sha256") for change in ("omit", "empty", "malformed")),
    *((f"mutate {name}", f"checkpoint changed across model load: {name}")
      for name in ("config.json", "tessera_serving_manifest.json", "b.safetensors", "model.safetensors.index.json")),
    ("replace shard", "checkpoint changed across model load: weight shard list"),
    ("invalid shard", "invalid checkpoint weight shard names"),
    ("absolute shard", "invalid checkpoint weight shard names"),
    ("missing shard", "missing checkpoint file: absent.safetensors"),
])
def test_explicit_refusals(tmp_path, fault, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        run_window(tmp_path, fault, explicit=True)
    assert not (tmp_path / "out.json").exists()


def test_index_added_during_shard_hash(tmp_path, monkeypatch):
    from tools import served_kl as kl

    real_sha = kl.sha256_file
    calls = 0

    def race_sha(path):
        nonlocal calls
        if path.name == "model.safetensors":
            calls += 1
            if calls == 2:
                (path.parent / "model.safetensors.index.json").write_text(json.dumps({
                    "weight_map": {"0": "model.safetensors"}}))
        return real_sha(path)

    monkeypatch.setattr(kl, "sha256_file", race_sha)
    with pytest.raises(ValueError, match=r"^checkpoint changed across model load: model\.safetensors\.index\.json$"):
        run_window(tmp_path)
    assert not (tmp_path / "out.json").exists()


def test_index_map_swapped_between_hash_and_inventory(tmp_path, monkeypatch):
    from tools import served_kl as kl

    real_inventory = kl.source_inventory
    real_json_identity = kl.json_identity

    def race_json_identity(path):
        data, sha = real_json_identity(path)
        if path.name == "model.safetensors.index.json":
            # Stamped map names tensor "wrong" while shard holds tensor "0".
            data = {"weight_map": {"wrong": "a.safetensors", "1": "b.safetensors"}}
        return data, sha

    monkeypatch.setattr(kl, "json_identity", race_json_identity)
    monkeypatch.setattr(kl, "source_inventory", real_inventory)
    with pytest.raises(ValueError, match="^invalid checkpoint weight map$"):
        run_window(tmp_path, explicit=True)
    assert not (tmp_path / "out.json").exists()


def test_symlink_checkpoint_pins_resolved_target(tmp_path):
    from pathlib import Path

    gate = tmp_path / "gate.safetensors"
    ids = torch.tensor([[0, 1, 0], [0, 1, 0]])
    save_file({"input_ids": ids}, str(gate))
    teacher = np.log(np.array([[.75, .25], [.5, .5]]))
    records = []
    for name in ("first.npy", "other.npy"):
        path = tmp_path / name
        np.save(path, teacher if name == "first.npy" else teacher[::-1])
        records.append({"path": name, "sha256": digest(path), "byte_count": path.stat().st_size,
                        "shape": [2, 2], "dtype": "float64"})
    manifest = tmp_path / "teacher_logits.json"
    manifest.write_text(json.dumps({
        "model": "bf16-teacher", "model_dtype": "bfloat16", "vocab_size": 2,
        "windows": records, "model_sha256": "1" * 64, "gate_ids_sha256": digest(gate),
    }))
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    for ckpt, val in ((ckpt_a, 1), (ckpt_b, 2)):
        ckpt.mkdir()
        save_file({"0": torch.tensor([val])}, ckpt / "model.safetensors")
        write_schemes(ckpt, "")
    link = tmp_path / "ckpt_link"
    link.symlink_to(ckpt_a)
    expected_bytes = (ckpt_a / "model.safetensors").read_bytes()
    loaded_bytes = []
    loaded_model_paths = []
    engine = Engine("")
    args = SimpleNamespace(
        checkpoint=link, gate_ids=gate, teacher_manifest=manifest, max_windows=1,
        out=tmp_path / "out.json", mode="eager", platform="gfx1201",
        gate_ids_sha256=digest(gate), tessera_commit="2" * 40, max_model_len=3, gpu_memory_utilization=.7,
    )

    def load_engine(model, **kwargs):
        loaded_model_paths.append(model)
        # Flip the symlink to ckpt_b during load, read from model path, then flip back to ckpt_a.
        link.unlink()
        link.symlink_to(ckpt_b)
        loaded_bytes.append((Path(model) / "model.safetensors").read_bytes())
        link.unlink()
        link.symlink_to(ckpt_a)
        runner = SimpleNamespace(model=engine)
        driver = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
        return SimpleNamespace(generate=engine.generate,
                               llm_engine=SimpleNamespace(model_executor=SimpleNamespace(driver_worker=driver)))

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=load_engine, SamplingParams=SimpleNamespace,
                                                           __version__="fixture"))
        patch.setattr("argparse.ArgumentParser.parse_args", lambda self: args)
        patch.setattr("tessera.serving.register", lambda: None)
        patch.setattr("tools.tessera_served_kl.declared_reference", lambda _: {"image": "fixture", "record": {}})
        patch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="synthetic", gcnArchName="gfx1201"))
        patch.setattr(torch.version, "hip", "6.4.0")
        patch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        patch.setenv("TESSERA_SERVE_MODE", "resident")
        main()
    receipt = json.loads(args.out.read_bytes())
    resolved_a = str(ckpt_a.resolve(strict=True))
    assert loaded_model_paths == [resolved_a]
    assert loaded_bytes == [expected_bytes]
    assert receipt["checkpoint"]["dir"] == resolved_a
    assert receipt["checkpoint"]["weight_shards"] == {"model.safetensors": digest(ckpt_a / "model.safetensors")}


def test_refuses_symlink_checkpoint_file(tmp_path):
    external = tmp_path / "external.safetensors"
    save_file({"0": torch.tensor([0])}, external)
    with pytest.raises(ValueError, match=r"^checkpoint file must not be a symlink: model\.safetensors$"):
        run_window(tmp_path, "symlink shard")
    assert not (tmp_path / "out.json").exists()


#: What a CUDA dense Linear and a CUDA routed expert stack stamp, read off their owners.
CUDA_PAIRS = ((FUSED_WINDOW_DENSE_SYMBOL, DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16), routed_class_launch_pair("value"))


def test_cuda_receipt(tmp_path):
    receipt = run_window(tmp_path, platform="sm_121", pairs=CUDA_PAIRS)
    assert receipt["status"] == "pass"
    runtime = receipt["runtime"]
    assert runtime["platform"] == "sm_121" and runtime["device"] == "NVIDIA GB10"
    assert runtime["versions"]["cuda"] == "13.0" and runtime["versions"]["hip"] is None
    routes = receipt["routes"]
    assert [*routes["dense"]["symbols"], *routes["dense"]["decoders"]] == list(CUDA_PAIRS[0])
    assert [*routes["routed_moe"]["symbols"], *routes["routed_moe"]["decoders"]] == list(CUDA_PAIRS[1])
    assert routes["dense"]["platforms"] == routes["routed_moe"]["platforms"] == ["sm_121"]


def test_rdna_receipt_records_hip(tmp_path):
    versions = run_window(tmp_path)["runtime"]["versions"]
    assert versions["hip"] == "6.4.0" and versions["cuda"] is None


@pytest.mark.parametrize(("platform", "probed", "pairs", "message"), [
    ("sm_121", None, (RDNA_DENSE_BF16_PAIR, CUDA_PAIRS[1]), f"non-sm_121 route for linear: {RDNA_DENSE_BF16_PAIR}"),
    ("sm_121", None, (CUDA_PAIRS[0], RDNA_ROUTED_BF16_PAIR), f"non-sm_121 route for experts: {RDNA_ROUTED_BF16_PAIR}"),
    ("sm_121", None, ((FUSED_WINDOW_DENSE_SYMBOL, DECODER_TORCH_WINDOW), CUDA_PAIRS[1]),
     f"non-sm_121 route for linear: {(FUSED_WINDOW_DENSE_SYMBOL, DECODER_TORCH_WINDOW)}"),
    ("sm_121", None, (CUDA_PAIRS[0], (MOE_GEMM_SYMBOL, DECODER_TORCH_STOCK)),
     f"non-sm_121 route for experts: {(MOE_GEMM_SYMBOL, DECODER_TORCH_STOCK)}"),
    # A routed launch stamped by a dense module is not that module's route.
    ("sm_121", None, (CUDA_PAIRS[1], CUDA_PAIRS[1]), f"non-sm_121 route for linear: {CUDA_PAIRS[1]}"),
    ("gfx1201", None, CUDA_PAIRS, f"non-RDNA route for linear: {CUDA_PAIRS[0]}"),
    ("sm_121", "sm_120", CUDA_PAIRS, "device platform sm_120, expected sm_121"),
    ("sm_121", "gfx1201", CUDA_PAIRS, "device platform gfx1201, expected sm_121"),
    ("gfx1201", "sm_121", None, "device platform sm_121, expected gfx1201"),
])
def test_refuses_platform_route(tmp_path, platform, probed, pairs, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        run_window(tmp_path, platform=platform, probed=probed, pairs=pairs)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize(("platform", "message"), [
    *((token, "--platform must be a platform token") for token in ("", "sm_abc", "sm121", "cuda", "gfx")),
    ("gfx1100", f"--platform gfx1100: RDNA serving needs one of {sorted(RDNA_REGDIRECT_PLATFORMS)}"),
])
def test_refuses_platform_token(tmp_path, platform, message):
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        run_window(tmp_path, platform=platform, probed="sm_121", pairs=CUDA_PAIRS)
    assert not (tmp_path / "out.json").exists()


def test_rdna_route_set_is_the_register_direct_set():
    """The RDNA arm still admits exactly the register-direct launches, each on its own structure."""
    from tools.tessera_served_kl import audit_routes

    for platform in sorted(RDNA_REGDIRECT_PLATFORMS):
        for pair in RDNA_REGDIRECT_PAIRS:
            layer = torch.nn.Module()
            structure, kind, other = (("routed_moe", "moe", "dense") if "_routed_" in pair[0]
                                      else ("dense", "dense", "routed_moe"))
            (family, contract), = {(family, row["activation_contract"]) for family, rows in ROUTE_LAUNCHES.items()
                                   for row in rows if (row["symbol"], row["decoder"]) == pair}
            spec = dict(structure=structure, family=family, activation_contract=contract)
            event = dict(kind=kind, symbol=pair[0], decoder=pair[1], platform=platform, state="served",
                         contract=contract, policy=f"{family}:resident")
            group = dict(symbols=set(), decoders=set(), platforms=set(), states=set(), module_dispatches={})
            audit_routes([(layer, event)], {layer: ("m", spec)}, platform,
                         {structure: group, other: dict(group, module_dispatches={"n": 1})})
            assert group["module_dispatches"] == {"m": 1}


#: Each CUDA tied vocabulary the exporter prices: (grid, activation contract, native_library).
TIED_CUDA = [("BF16", BF16_ACTIVATION_CONTRACT, "value"),
             ("E4M3", FP8_T1_UNFLOORED, "e4m3"), ("E4M3", FP8_T1_UNFLOORED, "e4m3mma"),
             ("E4M3", FP8_T2, "e4m3"), ("E4M3", FP8_T2, "e4m3mma"),
             ("E2M1x2", NVFP4_ACTIVATION_CONTRACT, "e2m1")]
TIED_OWNER = "model.embed_tokens"


def tied_owner_pairs(contract, library):
    """The (gather, projection) pairs the CUDA tied owner on ``library`` stamps."""
    from tessera.serving.tied_vocab import E2M1Vocabulary, FusedVocabulary

    owner = (E2M1Vocabulary(None, None) if library == "e2m1"
             else FusedVocabulary(SimpleNamespace(library=library), two_term=contract == FP8_T2))
    return owner.gather_pair, owner.launch_pair


def rdna_tied_pairs(grid, contract):
    family = {"BF16": "value", "E4M3": "e4m3", "E2M1x2": "e2m1"}[grid]
    return gather_pair(grid), rdna_launch_pair(family, structure="dense", two_term=contract == FP8_T2)


def audit_tied(spec, requested, pairs, *, owner_id=None, storage_id=None, **change):
    """Audit one gather and one projection event (a ``None`` pair omits it) of a tied owner on ``requested``."""
    from tools.tessera_served_kl import audit_routes

    layer = torch.nn.Module()
    plane = torch.zeros(4, dtype=torch.int32)
    layer.quant_method = SimpleNamespace(resident_tensors=lambda module: [("plane", plane)])
    route = dict(platform=requested, state="served", contract=spec["activation_contract"], policy=spec["family"] + ":resident",
                 owner_id=id(layer) if owner_id is None else owner_id,
                 storage_id=storage_identity([("plane", plane)]) if storage_id is None else storage_id)
    events = [(layer, dict(route, kind=kind, symbol=pair[0], decoder=pair[1], **change))
              for kind, pair in zip(("tied_vocab_gather", "tied_vocab_projection"), pairs) if pair]
    group = dict(symbols=set(), decoders=set(), platforms=set(), states=set(), module_dispatches={})
    audit_routes(events, {layer: (TIED_OWNER, spec)}, requested, {"tied_vocab": group})
    return group


def tied_spec(grid, contract, library=None):
    spec = dict(structure="tied_vocab", grid=grid, activation_contract=contract, family=route_family_for_grid(grid))
    return spec if library is None else dict(spec, native_library=library)


@pytest.mark.parametrize(("grid", "contract", "library"), TIED_CUDA)
def test_audits_cuda_tied_vocab(grid, contract, library):
    pairs = tied_owner_pairs(contract, library)
    group = audit_tied(tied_spec(grid, contract, library), "sm_121", pairs)
    assert group["module_dispatches"] == {TIED_OWNER: 2}
    assert group["symbols"] == {p[0] for p in pairs} and group["decoders"] == {p[1] for p in pairs}
    assert group["platforms"] == {"sm_121"}


@pytest.mark.parametrize(("grid", "contract"), sorted({(grid, contract) for grid, contract, _ in TIED_CUDA}))
def test_audits_rdna_tied_vocab(grid, contract):
    group = audit_tied(tied_spec(grid, contract), "gfx1201", rdna_tied_pairs(grid, contract))
    assert group["module_dispatches"] == {TIED_OWNER: 2}


@pytest.mark.parametrize("case", range(len(TIED_CUDA)))
def test_refuses_cuda_tied_vocab(case):
    grid, contract, library = TIED_CUDA[case]
    spec, pairs = tied_spec(grid, contract, library), tied_owner_pairs(contract, library)
    unexpected = f"^unexpected tied_vocab route for {TIED_OWNER}: "
    # Another priced library's launches, an RDNA launch, and another activation contract.
    for other in (tied_owner_pairs(*TIED_CUDA[(case + 1) % len(TIED_CUDA)][1:]), rdna_tied_pairs(grid, contract)):
        with pytest.raises(ValueError, match=unexpected):
            audit_tied(spec, "sm_121", other)
    with pytest.raises(ValueError, match=unexpected):
        audit_tied(spec, "sm_121", pairs, contract="other")
    with pytest.raises(ValueError, match=unexpected):
        audit_tied(spec, "sm_121", pairs, policy="other")
    for missing in ((pairs[0], None), (None, pairs[1])):
        with pytest.raises(ValueError, match=f"^missing tied_vocab gather or projection for {TIED_OWNER}$"):
            audit_tied(spec, "sm_121", missing)
    for mismatch in ({"owner_id": 0}, {"storage_id": "other"}):
        with pytest.raises(ValueError, match=f"^tied_vocab owner or storage mismatch for {TIED_OWNER}$"):
            audit_tied(spec, "sm_121", pairs, **mismatch)
    with pytest.raises(ValueError, match="^route platform for model.embed_tokens: gfx1201, expected sm_121$"):
        audit_tied(spec, "sm_121", pairs, platform="gfx1201")
    # The CUDA launches on an RDNA platform, and an unpriced or mispriced library on CUDA.
    with pytest.raises(ValueError, match=f"^{TIED_OWNER}: tied_vocab is priced for CUDA, but the platform is gfx1201$"):
        audit_tied(spec, "gfx1201", pairs)
    with pytest.raises(ValueError, match=unexpected):
        audit_tied(tied_spec(grid, contract), "gfx1201", pairs)
    with pytest.raises(ValueError, match=f"^{TIED_OWNER}: tied_vocab is priced for RDNA, but the platform is sm_121$"):
        audit_tied(tied_spec(grid, contract), "sm_121", pairs)
    for wrong in ("e2m1" if library != "e2m1" else "value", "bogus"):
        with pytest.raises(ValueError, match=f"^{TIED_OWNER}: a CUDA {grid} tied_vocab needs native_library in "):
            audit_tied(tied_spec(grid, contract, wrong), "sm_121", pairs)


def test_audit_binds_fp8_launch_and_contract_to_priced_module():
    from tools.tessera_served_kl import audit_routes

    layer = torch.nn.Module()
    spec = dict(family="TESSERA_FP8", activation_contract=FP8_T2, structure="dense")
    pair = rdna_launch_pair("e4m3", structure="dense", two_term=True)
    single = rdna_launch_pair("e4m3", structure="dense")
    event = dict(kind="dense", symbol=pair[0], decoder=pair[1], platform="gfx1201", state="served",
                 contract=FP8_T2, policy="TESSERA_FP8:resident")
    group = dict(symbols=set(), decoders=set(), platforms=set(), states=set(), module_dispatches={})

    def audit(**change):
        audit_routes([(layer, dict(event, **change))], {layer: ("linear", spec)}, "gfx1201", {"dense": group})

    audit()
    for change in (dict(contract="fp8_per_token_dynamic"), dict(policy="TESSERA_BF16:resident"),
                   dict(symbol=single[0], decoder=single[1]),
                   dict(symbol=single[0], decoder=single[1], contract="fp8_per_token_dynamic")):
        with pytest.raises(ValueError, match="linear"):
            audit(**change)
