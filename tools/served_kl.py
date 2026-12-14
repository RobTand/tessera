"""Verify full-vocabulary teacher data and score teacher-forced rows in nats."""
from __future__ import annotations

import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics

import numpy as np
from safetensors.torch import load
import torch

from tessera.checkpoint_identity import SourceSnapshot, sha256_file, source_inventory, unique_json_pairs


# PrismaQuant's compact teacher window holds raw head logits. NumPy has no
# BF16, so a BF16 window holds the raw bits as little-endian uint16.
LOGIT_SCHEMA = "prismaquant.pact_teacher_logits.v2"
WINDOW_STORAGE = {"bfloat16": "<u2", "float16": "<f2", "float32": "<f4", "float64": "<f8"}


def require(condition, field):
    if not condition:
        raise ValueError(field)


def json_identity(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=unique_json_pairs), hashlib.sha256(data).hexdigest()


def _file_fingerprint(path: Path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"checkpoint file must not be a symlink: {path.name}") from exc
        raise
    try:
        status = os.fstat(fd)
    finally:
        os.close(fd)
    require(stat.S_ISREG(status.st_mode), f"checkpoint file must be regular: {path.name}")
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _require_snapshot_stable(watch: SourceSnapshot):
    try:
        watch.require_unchanged()
    except ValueError as exc:
        text = str(exc)
        prefix = "source changed during export: "
        if text.startswith(prefix):
            changed = Path(text.removeprefix(prefix)).name
            raise ValueError(f"checkpoint changed across model load: {changed}") from exc
        raise


def checkpoint_snapshot(checkpoint):
    """Read the metadata and hash the exact files it selects."""
    index = checkpoint / "model.safetensors.index.json"
    files = {}
    metadata = {}
    try:
        require(checkpoint == checkpoint.resolve(strict=True), f"checkpoint path must be resolved: {checkpoint}")
        watch = SourceSnapshot(checkpoint, _file_fingerprint)
        for path in (checkpoint / "config.json", checkpoint / "tessera_serving_manifest.json", index):
            if path == index and not path.exists():
                continue
            watch.watch(path)
            try:
                metadata[path.name], files[path.name] = json_identity(path)
            except ValueError as exc:
                raise ValueError(f"invalid checkpoint file: {path.name}: {exc}") from exc
        if index.name in metadata:
            mapping = metadata[index.name].get("weight_map")
            require(isinstance(mapping, dict) and mapping, "invalid checkpoint weight map")
            names = mapping.values()
            require(all(isinstance(n, str) and Path(n).name == n and n.endswith(".safetensors")
                        for n in names), "invalid checkpoint weight shard names")
            inventory = source_inventory(checkpoint, snapshot=watch)
            require(inventory == mapping, "invalid checkpoint weight map")
        else:
            inventory = source_inventory(checkpoint, snapshot=watch)
            require(not index.exists(), "checkpoint changed across model load: model.safetensors.index.json")
            names = inventory.values()
        shards = {name: sha256_file(checkpoint / name) for name in sorted(set(names))}
        if index.name not in metadata:
            require(not index.exists(), "checkpoint changed across model load: model.safetensors.index.json")
        _require_snapshot_stable(watch)
    except FileNotFoundError as exc:
        raise ValueError(f"missing checkpoint file: {Path(exc.filename).name}") from exc
    return files, shards, metadata, watch


def verify_checkpoint(before, after):
    files, shards, _, before_watch = before
    current_files, current_shards, _, after_watch = after
    require(shards.keys() == current_shards.keys(), "checkpoint changed across model load: weight shard list")
    for name in files.keys() | current_files.keys():
        require(files.get(name) == current_files.get(name), f"checkpoint changed across model load: {name}")
    for name, digest in shards.items():
        require(digest == current_shards[name], f"checkpoint changed across model load: {name}")
    _require_snapshot_stable(before_watch)
    _require_snapshot_stable(after_watch)


def logprob_atol(dtype, vocab, logp=0.0):
    # Budget one rounding per tree level, plus shift, exp, and log.
    # The final subtraction scales with |logp|. Two evaluations each spend eps/2 per rounding.
    tree_depth = (vocab - 1).bit_length()
    return torch.finfo(dtype).eps * (tree_depth + 3 + abs(logp))


def check_teacher(teacher):
    require(teacher.ndim == 2 and min(teacher.shape) > 0, "teacher shape")
    require(teacher.dtype == torch.float64, "teacher dtype must be float64")
    require(torch.isfinite(teacher).all(), "nonfinite teacher logp")
    tolerance = logprob_atol(teacher.dtype, teacher.shape[1])
    require((teacher.logsumexp(-1).abs() <= tolerance).all(), "teacher logp normalization")


def full_vocab_kl_rows(teacher_logp, student_logits, *, targets=None):
    """Return one observation per row. Preserve the sign of FP64 rounding error."""
    teacher = torch.as_tensor(teacher_logp)
    student = torch.as_tensor(student_logits)
    check_teacher(teacher)
    require(student.shape == teacher.shape, "student logits shape differs from teacher")
    require(student.is_floating_point() and torch.isfinite(student).all(), "nonfinite or non-float student logits")
    student = student.double().log_softmax(-1)
    teacher = teacher.to(student.device)
    delta = teacher - student
    forward = (teacher.exp() * delta).sum(-1)
    reverse = -(student.exp() * delta).sum(-1)
    require(torch.isfinite(forward).all() and torch.isfinite(reverse).all(), "nonfinite KL")
    rows = {"kl_teacher_to_student": forward.tolist(), "kl_student_to_teacher": reverse.tolist(),
            "top1": (teacher.argmax(-1) == student.argmax(-1)).tolist()}
    if targets is not None:
        labels = torch.as_tensor(targets, device=student.device)
        require(labels.shape == student.shape[:1] and labels.dtype in (torch.int32, torch.int64)
                and ((labels >= 0) & (labels < student.shape[1])).all(), "target shape, dtype or vocabulary")
        rows["nll"] = (-student.gather(1, labels.long()[:, None])).flatten().tolist()
    return rows


def summarize(chunks):
    def values(key):
        return [v for chunk in chunks for v in chunk[key]]

    top1 = values("top1")
    result = {"positions": len(top1), "top1_agreement": statistics.mean(top1)}
    for key in ("kl_teacher_to_student", "kl_student_to_teacher"):
        data = values(key)
        p95, p99 = np.quantile(data, [.95, .99], method="linear")
        result[key] = {"min": min(data), "max": max(data), "mean": statistics.mean(data),
                       "p95": float(p95), "p99": float(p99)}
    if "nll" in chunks[0]:
        result["nll"] = statistics.mean(values("nll"))
        result["ppl"] = math.exp(result["nll"])
    return result


def load_corpus(manifest_path, gate_path, gate_sha256=None):
    manifest, identity = json_identity(manifest_path)
    records = manifest["windows"]
    require(isinstance(records, list) and records, "teacher windows")
    declared = manifest.get("shape")
    if declared is None:
        declared = [len(records), *records[0]["shape"]]
    require(len(declared) == 3 and all(type(n) is int and n > 0 for n in declared), "teacher shape")
    count, positions, vocab = declared
    require(len(records) == count and manifest.get("vocab_size", vocab) == vocab, "teacher shape or vocab_size")
    stored = manifest.get("stored_dtype", "float64")
    # A legacy manifest without a schema holds only FP64 log-probabilities.
    compact = manifest.get("schema") == LOGIT_SCHEMA
    require(stored in WINDOW_STORAGE and compact == (stored != "float64") and (compact or "schema" not in manifest),
            "teacher schema or stored_dtype")
    require(all(r.get("dtype", "float64") == stored for r in records), "teacher window dtype differs from stored_dtype")
    gate_bytes = gate_path.read_bytes()
    digest = hashlib.sha256(gate_bytes).hexdigest()
    teacher = {"manifest_path": str(manifest_path), "manifest_sha256": identity, "vocab_size": vocab,
               "stored_dtype": stored, "windows": []}
    has_model, has_dtype = "model" in manifest, "model_dtype" in manifest
    require(has_model == has_dtype, "teacher manifest: partial model metadata")
    bindings = manifest
    if has_model:
        model, dtype = manifest["model"], manifest["model_dtype"]
    else:
        companion = manifest_path.with_name("teacher_receipt.json")
        capture, capture_sha = json_identity(companion)
        require(capture.get("teacher_logits_index_sha256") == identity, "teacher receipt identity: teacher_logits_index_sha256")
        for key in ("gate_ids_sha256", "model_sha256"):
            if key in manifest:
                require(capture.get(key) == manifest[key], f"teacher receipt identity: {key}")
        bindings = capture
        engine = capture.get("engine")
        model = capture.get("model")
        dtype = engine.get("dtype") if isinstance(engine, dict) else None
        teacher.update(capture_receipt_path=str(companion), capture_receipt_sha256=capture_sha)
    for key in ("gate_ids_sha256", "model_sha256"):
        value = bindings.get(key)
        require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"teacher manifest: invalid {key}")
    require(digest == bindings["gate_ids_sha256"] and gate_sha256 in (None, digest), "gate_ids sha256")
    teacher["model_sha256"] = bindings["model_sha256"]
    ids = load(gate_bytes)["input_ids"]
    require(tuple(ids.shape) == (count, positions + 1), "gate_ids shape")
    require(ids.dtype in (torch.int32, torch.int64) and int(ids.min()) >= 0 and int(ids.max()) < vocab,
            "gate_ids dtype or token outside vocabulary")
    require(isinstance(model, str) and model and dtype in ("bfloat16", "bf16"), "BF16 teacher model and dtype")
    teacher.update(model=model, dtype=dtype)
    gate = {"path": str(gate_path), "sha256": digest, "windows": count, "rows": positions + 1}
    return ids.tolist(), gate, teacher, records


def load_window(directory, record, shape):
    """Hash and decode the same .npy bytes, including its header, to FP64 log-probabilities."""
    path = directory / record["path"]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(digest == record["sha256"], f"{path}: sha256")
    require(len(data) == record.get("byte_count", len(data)), f"{path}: byte_count")
    window = np.load(io.BytesIO(data), allow_pickle=False)
    dtype = record.get("dtype", "float64")
    require(window.dtype.str == WINDOW_STORAGE[dtype], f"{path}: dtype")
    require(window.shape == shape and tuple(record.get("shape", shape)) == shape, f"{path}: shape")
    logp = torch.from_numpy(window.view("<i2") if dtype == "bfloat16" else window)
    if dtype != "float64":
        logits = logp.view(torch.bfloat16) if dtype == "bfloat16" else logp
        require(torch.isfinite(logits).all(), f"{path}: nonfinite teacher logits")
        logp = logits.double().log_softmax(-1)
    return logp, {"path": str(path), "sha256": digest, "dtype": dtype, "shape": list(shape)}


def sampler_anchor(logits, token, served_logp, position, vocab):
    require(logits.shape == (1, vocab), "sampler logits shape")
    require(type(token) is int and 0 <= token < vocab, "sampler anchor token")
    require(torch.isfinite(logits).all(), "nonfinite sampler logits")
    head = logits[0].float().log_softmax(-1)
    observed = float(head[token])
    delta = abs(observed - served_logp)
    agrees = bool(head[token] == head.max())
    tolerance = logprob_atol(torch.float32, vocab, observed)
    require(delta <= tolerance and agrees, f"sampler anchor at {position}: delta={delta}, argmax_agrees={agrees}")
    return {"token": token, "position": position, "served_logp": served_logp, "head_logp": observed,
            "abs_delta": delta, "tolerance": tolerance, "argmax_agrees": agrees, "ok": True}


def prompt_alignment(prompt_logprobs, targets, head_logps, vocab):
    """Compare vLLM's observed next-token logprob with the exact row used for KL."""
    require(prompt_logprobs is not None, "prompt_logprobs missing")
    require(len(prompt_logprobs) == len(targets) + 1 and prompt_logprobs[0] is None, "prompt_logprobs shape")
    deltas, tolerances = [], []
    for position, (observed, token, head_logp) in enumerate(zip(prompt_logprobs[1:], targets, head_logps, strict=True)):
        require(observed is not None and token in observed, f"prompt_logprobs missing token at {position + 1}")
        value = observed[token]
        delta = abs(getattr(value, "logprob", value) - head_logp)
        tolerance = logprob_atol(torch.float32, vocab, head_logp)
        require(delta <= tolerance, f"prompt_logprobs at {position + 1}: delta={delta}")
        deltas.append(delta)
        tolerances.append(tolerance)
    return {"verified": True, "verified_positions": len(deltas), "max_abs_delta": max(deltas),
            "tolerance": max(tolerances)}
