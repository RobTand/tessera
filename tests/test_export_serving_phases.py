"""Exercise the dense handoff across independent exporter processes."""
import json
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from child_env import child_env

from tessera import export_serving
from tessera import cached_unit
from tessera.activation_source import ActivationSource
from tessera.alphabet import E4M3_GRID
from tessera.fused import parse_fused
from tessera.serving_parts import source_identity


_RUN = """
from functools import partial
import os
import sys
from tessera import export_serving as exporter

def forbidden(*args, **kwargs):
    raise AssertionError("unexpected exporter phase")

phase = sys.argv.pop(1)
# Attest two roles cut from one source tensor.
exporter.output_partitions = lambda census, module: [64, 64]
exporter.encode_linear_planes = partial(exporter.encode_linear_planes, scale_refit=0)
if phase.startswith("produce"):
    exporter.CachedExpertIntake = forbidden
    exporter.packed_expert_weight = forbidden
    exporter.pack_fused = forbidden
    exporter.save_serving_shard = forbidden
    if phase == "produce-interrupt":
        encode = exporter.encode_linear_planes
        def interrupted(weight, *, name, **kwargs):
            if name.endswith("[64:128]"):
                os._exit(17)
            return encode(weight, name=name, **kwargs)
        exporter.encode_linear_planes = interrupted
elif phase == "pack":
    exporter.encode_linear_planes = forbidden
    exporter.encode_linears_planes = forbidden
exporter.main()
"""


def _args(src, out, plan, *args):
    return [str(src), str(out), "--plan-json", str(plan), "--device", "cpu",
            "--allow-unrouted", "--allow-unserveable", "--cached-intake-threads", "1",
            *map(str, args)]


def _run(phase, src, out, plan, *args):
    return subprocess.run(
        [sys.executable, "-c", _RUN, phase, *_args(src, out, plan, *args)],
        capture_output=True, text=True, timeout=300,
        env=child_env(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
    )


def _read(path):
    return json.loads(path.read_text())


def test_dense_handoff_across_processes(tmp_path, monkeypatch):
    src = tmp_path / "source"
    src.mkdir()
    stack = "model.layers.0.feed_forward.experts"
    dense = "model.layers.0.feed_forward.w2.weight"
    rng = torch.Generator().manual_seed(1466)
    tensors = {name: torch.randn(128, 128, generator=rng).bfloat16()
               for name in (dense, *(f"{stack}.0.{role}.weight" for role in ("w1", "w3", "w2")))}
    tensors["model.layers.0.input_layernorm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    save_file(tensors, src / "model.safetensors")
    config = {"architectures": ["Lfm2MoeForCausalLM"], "hidden_size": 128,
              "moe_intermediate_size": 128, "num_experts": 1}
    (src / "config.json").write_text(json.dumps(config))
    plan = tmp_path / "plan.json"
    recipe = {"grid": "E4M3", "q256": 1024}
    plan.write_text(json.dumps({dense: recipe, stack: recipe}))
    hessian = tmp_path / "fit.pt"
    hessians = {name.removesuffix(".weight"): torch.diag(torch.linspace(1, 2, 128))
                for name, tensor in tensors.items() if tensor.ndim == 2}
    provenance = {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}
    torch.save({"H": hessians, "provenance": provenance}, hessian)
    calibration = ("--hessian", hessian, "--refit-metric", "plain")

    bundle = tmp_path / "dense"
    digests = tmp_path / "digests"
    digests.mkdir()
    digest_cache = ("--source-digest-cache", digests)
    producer = _run("produce", src, bundle, plan, "--encode-dense-only",
                    *calibration, *digest_cache)
    assert producer.returncode == 0, producer.stdout + producer.stderr
    manifest_path = bundle / "manifest.json"
    original_manifest = manifest_path.read_text()
    records = _read(manifest_path)["units"]
    assert len(records) == 2
    assert not (bundle / "model.safetensors").exists()

    baseline = tmp_path / "baseline"
    result = _run("baseline", src, baseline, plan, *calibration)
    assert result.returncode == 0, result.stdout + result.stderr
    baseline_tensors = load_file(baseline / "model.safetensors")
    projection = export_serving.project_expert_plan(
        {name: list(tensor.shape) for name, tensor in tensors.items()}, config, {stack: recipe})
    experts = tmp_path / "experts"
    experts.mkdir()
    activation = ActivationSource.from_capture(hessian, refit_objective="plain")
    original = {}
    for index, unit in enumerate(projection["stacks"][stack]["units"]):
        name = unit["tensor"].removesuffix(".weight")
        blob, = parse_fused(baseline_tensors[unit["wire"]].numpy().tobytes())
        identity = cached_unit.unit_input_identity(
            tensors[unit["source_tensor"]], unit, E4M3_GRID, 1024, activation=activation)
        filename = f"{index}.tessera"
        (experts / filename).write_bytes(blob.blob)
        original[name] = cached_unit.make_unit_record(blob.blob, identity, filename=filename)
    expert_manifest = experts / "manifest.json"
    expert_manifest.write_text(json.dumps({"schema": cached_unit.CACHE_SCHEMA,
                                           "source": source_identity(src), "units": original}))

    def pack_args(dense_manifest):
        return ("--dense-cache", dense_manifest, "--cached-expert-units", expert_manifest,
                *calibration, *digest_cache)

    def forbidden(*args, **kwargs):
        pytest.fail("cached pack attempted a checkpoint encode")

    monkeypatch.setattr(export_serving, "encode_linear_planes", forbidden)
    monkeypatch.setattr(export_serving, "encode_linears_planes", forbidden)
    monkeypatch.setattr(export_serving, "output_partitions", lambda census, module: [64, 64])

    def pack_here(label, dense_manifest):
        monkeypatch.setattr(sys, "argv", ["export", *_args(
            src, tmp_path / label, plan, *pack_args(dense_manifest))])
        export_serving.main()

    def refuse(label, error, dense_manifest=manifest_path, exception=ValueError):
        with pytest.raises(exception, match=error):
            pack_here(label, dense_manifest)
        assert not (tmp_path / label / "tessera_serving_manifest.json").exists()

    interrupted = tmp_path / "interrupted"
    result = _run("produce-interrupt", src, interrupted, plan, "--encode-dense-only", *calibration)
    assert result.returncode == 17, result.stdout + result.stderr
    assert (interrupted / "unit-0.tessera").is_file()
    refuse("incomplete", "manifest.json", interrupted / "manifest.json", FileNotFoundError)
    unpublished = bundle / ".manifest.json.partial"
    unpublished.write_text(original_manifest)
    refuse("unpublished", "published manifest.json", unpublished)

    key, other = records
    broken = _read(manifest_path)
    del broken["units"][key]
    manifest_path.write_text(json.dumps(broken))
    refuse("missing", "coverage")

    broken = json.loads(original_manifest)
    broken["units"][other]["file"] = broken["units"][key]["file"]
    manifest_path.write_text(json.dumps(broken))
    refuse("duplicate", "duplicate cached unit filename")

    broken = json.loads(original_manifest)
    broken["units"][key]["identity"]["dense_role"]["padding_rows"] = 1
    manifest_path.write_text(json.dumps(broken))
    refuse("geometry", "dense_role identity mismatch")
    manifest_path.write_text(original_manifest)

    wire = bundle / records[key]["file"]
    blob = wire.read_bytes()
    wire.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    refuse("corrupt", "blob size/sha256 mismatch")
    wire.write_bytes(blob)

    plan_text = plan.read_text()
    plan.write_text(plan_text + "\n")
    refuse("stale-plan", "export_inputs identity mismatch")
    plan.write_text(plan_text)

    shard = src / "model.safetensors"
    shard_bytes = shard.read_bytes()
    tensors[dense][0, 0] = 0
    save_file(tensors, shard)
    refuse("changed-source", "source checkpoint identity mismatch")
    shard.write_bytes(shard_bytes)

    hessian_bytes = hessian.read_bytes()
    hessians[dense.removesuffix(".weight")][0, 0] *= 2
    torch.save({"H": hessians, "provenance": provenance}, hessian)
    refuse("changed-calibration", "calibration identity mismatch")
    hessian.write_bytes(hessian_bytes)

    def fail_write(*args, **kwargs):
        raise OSError("test shard write failed")

    monkeypatch.setattr(export_serving, "save_serving_shard", fail_write)
    refuse("write-failed", "test shard write failed", exception=OSError)
    assert manifest_path.read_text() == original_manifest
    assert wire.read_bytes() == blob

    packed = tmp_path / "packed"
    result = _run("pack", src, packed, plan, *pack_args(manifest_path))
    assert result.returncode == 0, result.stdout + result.stderr
    actual = load_file(packed / "model.safetensors")
    assert actual.keys() == baseline_tensors.keys()
    assert all(torch.equal(actual[name], tensor) for name, tensor in baseline_tensors.items())
    assert _read(packed / "config.json") == _read(baseline / "config.json")
