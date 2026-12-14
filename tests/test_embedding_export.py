"""Cached input vocabulary export on CPU."""
import hashlib
import json
import sys
import threading

import pytest

from _serving_wire import inline_unit
import torch
from safetensors.torch import load_file, save_file

from cached_producer_support import _distinct_producer
from tessera.historical_producer import load_historical_producer
from tessera import cached_unit, embedding_export, export_serving
from tessera.fused import parse_fused
from tessera.serving_parts import source_identity


def run_export(monkeypatch, src, out, plan, *options):
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--device", "cpu",
                                     "--layers", "0", "--fit-tp-size", "2",
                                     "--plan-json", str(plan), *map(str, options)])
    export_serving.main()


@pytest.mark.parametrize("owner,architecture,grid,q256", [
    ("model.embed_tokens", "Qwen3ForCausalLM", "BF16", 1024),
    ("model.language_model.embed_tokens", "Qwen4MoeForConditionalGeneration", "E2M1x2", 896),
    ("language_model.model.embed_tokens", "Qwen4MoeForConditionalGeneration", "E4M3", 960),
])
def test_cached_embedding_checkpoint(tmp_path, monkeypatch, owner, architecture, grid, q256):
    key = owner + ".weight"
    src, out, twin = (tmp_path / name for name in ("src", "out", "twin"))
    src.mkdir()
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(97)).bfloat16()
    save_file({key: weight, "lm_head.weight": weight.flip([0])}, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(dict(architectures=[architecture], hidden_size=64,
                                                     vocab_size=96, tie_word_embeddings=False)))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({key: dict(grid=grid, q256=q256), "lm_head.weight": "PASSTHROUGH"}))
    monkeypatch.setattr(export_serving.time, "strftime", lambda *args: "2026-01-01T00:00:00")
    capture_options = []
    if owner == "model.embed_tokens":
        capture = tmp_path / "hessian.pt"
        torch.save({"H": {"other.projection": torch.eye(64)}, "provenance": {
            "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}}, capture)
        capture_options = ["--hessian", capture]
    run_export(monkeypatch, src, out, plan, "--stock-twin", twin, *capture_options)
    reference = tmp_path / "fresh"
    reference_twin = tmp_path / "fresh-twin"
    out.rename(reference)
    twin.rename(reference_twin)
    wire = load_file(reference / "model.safetensors")[owner + ".wire_bytes"]
    member, = parse_fused(wire.numpy().tobytes())
    blob = inline_unit(reference, member)
    store = tmp_path / "store"
    store.mkdir()
    path = store / "embedding.tessera"
    path.write_bytes(blob)
    path.chmod(0o444)
    before = path.stat()

    historical = None
    if owner == "model.language_model.embed_tokens":
        package, seal = _distinct_producer(tmp_path / "producer")
        historical = load_historical_producer(package, seal)
    identity = export_serving.cached_input_identity(historical, weight, key, None, export_serving.grid_for(grid), q256)
    assert identity["calibration"] is None
    record = cached_unit.make_unit_record(blob, identity, filename=str(path))
    cache = tmp_path / "receipts" / "manifest.json"
    cache.parent.mkdir()
    manifest = {"schema": cached_unit.CACHE_SCHEMA, "source": source_identity(src), "units": {owner: record}}

    def adopt(destination, *extra):
        doc = manifest
        if historical:
            child = cache.parent / "child.json"
            child.write_text(json.dumps(doc))
            doc = {"schema": cached_unit.COMPOSED_CACHE_SCHEMA, "source": manifest["source"], "children": [{
                "manifest": {"path": str(child), "sha256": hashlib.sha256(child.read_bytes()).hexdigest()},
                "producer_package": {"path": str(package), "sha256": seal}}]}
        cache.write_text(json.dumps(doc))
        pin = ["--cached-units-sha256", hashlib.sha256(cache.read_bytes()).hexdigest()] if historical else []
        run_export(monkeypatch, src, destination, plan, "--cached-units", cache, *pin, *capture_options, *extra)

    monkeypatch.setattr(embedding_export, "encode_linear", lambda *a, **kw: pytest.fail("embedding re-encoded"))
    adopt(out, "--stock-twin", twin)
    for actual, expected in ((out, reference), (twin, reference_twin)):
        for filename in ("model.safetensors", "config.json"):
            assert (actual / filename).read_bytes() == (expected / filename).read_bytes()
    name = export_serving.STOCK_TWIN_MANIFEST_NAME
    assert (twin / name).read_bytes() == (reference_twin / name).read_bytes()
    name = export_serving.WIRE_MANIFEST_NAME
    actual = json.loads((out / name).read_bytes())
    receipt = actual.pop("cached_units")
    assert receipt["planned_units"] == receipt["intake"]["blob_only_units"] == 1
    assert receipt["intake"]["units"] == 0
    role, = actual["modules"][owner]["roles"]
    assert role.pop("cached_blob_sha256") == record["blob_sha256"]
    assert json.dumps(actual, separators=(",", ":")).encode() == (reference / name).read_bytes()
    assert path.stat().st_ctime_ns == before.st_ctime_ns and path.stat().st_nlink == 1

    if historical:
        assert set(receipt["producer_packages"]) == {seal}
    if owner != "model.embed_tokens":
        return
    with monkeypatch.context() as patch:
        def refuse_decode(*args, **kwargs):
            raise ValueError("embedding decode failed")
        patch.setattr(embedding_export, "read_unit_artifact", refuse_decode)
        with pytest.raises(ValueError, match="embedding decode failed"):
            adopt(tmp_path / "verify-without-twin")
    with monkeypatch.context() as patch:
        patch.delitem(manifest["units"], owner)
        with pytest.raises(ValueError, match="coverage.*missing"):
            adopt(tmp_path / "missing-embedding")
    for index, (field, changed, reason) in enumerate((
            ("source", {**identity["source"], "sha256": "0" * 64}, "source identity"),
            ("calibration", {}, "calibration identity"),
            ("recipe", {**identity["recipe"], "q256": q256 + 1}, "recipe identity"),
            ("recipe", {**identity["recipe"], "grid": "E4M3"}, "recipe identity"),
            ("recipe", {**identity["recipe"], "body": "TCQ"}, "recipe identity"),
            ("encoder_source_sha256", "0" * 64, "encoder_source_sha256 identity"))):
        record["identity"] = {**identity, field: changed}
        with pytest.raises(ValueError, match=reason):
            adopt(tmp_path / f"wrong-{index}")
    record["identity"] = identity
    for field, changed in (("blob_bytes", len(blob) + 1), ("blob_sha256", "0" * 64)):
        with monkeypatch.context() as patch:
            patch.setitem(record, field, changed)
            with pytest.raises(ValueError, match="size/sha256"):
                adopt(tmp_path / field)
    other = store / "changed.tessera"
    other.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    record["file"] = str(other)
    with pytest.raises(ValueError, match="size/sha256"):
        adopt(tmp_path / "corrupt")
    record["file"] = str(store / "absent.tessera")
    with pytest.raises(FileNotFoundError, match="absent.tessera"):
        adopt(tmp_path / "missing")


@pytest.mark.parametrize("fail_read", [False, "first", "trailing", None])
def test_blob_reads_overlap_in_order_and_close(tmp_path, fail_read):
    keys = ("first", "second", "third", "fourth")
    store = tmp_path / "wires"
    store.mkdir()
    records = {}
    for key, value in zip(keys, b"abcd"):
        data = bytes([value])
        path = store / (key + ".tessera")
        path.write_bytes(data)
        records[key] = dict(file=str(path), identity={"unit": key}, blob_bytes=1,
                            blob_sha256=hashlib.sha256(data).hexdigest())
    manifest = dict(schema=cached_unit.CACHE_SCHEMA, source={}, units=records)
    bundle = cached_unit.CachedUnitBundle(manifest, tmp_path, set(keys), {})
    tasks = [(None, key, key) for key in keys]
    first_started = threading.Event()
    second_ready = threading.Event()
    if fail_read == "first":
        (store / "first.tessera").write_bytes(b"x")
    elif fail_read == "trailing":
        (store / "fourth.tessera").write_bytes(b"x")
    started, workers = [], set()

    def read(handle, shard, name, key):
        workers.add(threading.current_thread())
        started.append(key)
        if key == "first":
            first_started.set()
            assert second_ready.wait(30)
        if key == "second":
            assert first_started.wait(30)
        data, _ = bundle.read(key)
        if key == "second":
            second_ready.set()
        return data

    intake = export_serving.CachedExpertIntake(lambda shard: pytest.fail("blob read opened a source shard"),
        tasks, read, threads=2, window_units=4, window_bytes=2, estimate=lambda key: records[key]["blob_bytes"])
    try:
        intake.prime()
        assert second_ready.wait(30)
        assert sorted(started) == ["first", "second"]
        if fail_read == "first":
            with pytest.raises(ValueError, match="first.tessera.*size/sha256"):
                intake.take(*tasks[0])
        elif fail_read == "trailing":
            assert b"".join(intake.take(*task) for task in tasks[:3]) == b"abc"
            with pytest.raises(ValueError, match="fourth.tessera.*size/sha256"):
                intake.take(*tasks[3])
        elif fail_read is False:
            assert b"".join(intake.take(*task) for task in tasks) == b"abcd"
        assert intake.peak_in_flight_bytes == 2
    finally:
        intake.close()
    assert workers and all(not worker.is_alive() for worker in workers)


def test_partition_cached_manifest_uses_one_snapshot(tmp_path, monkeypatch):
    import os

    owner = "model.embed_tokens"
    key = owner + ".weight"
    src, fresh_out, part_out = (tmp_path / name for name in ("src", "fresh", "part"))
    src.mkdir()
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(31)).bfloat16()
    save_file({key: weight, "lm_head.weight": weight.flip([0])}, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(dict(architectures=["Qwen3ForCausalLM"], hidden_size=64,
                                                     vocab_size=96, tie_word_embeddings=False)))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({key: dict(grid="BF16", q256=1024), "lm_head.weight": "PASSTHROUGH"}))
    run_export(monkeypatch, src, fresh_out, plan)
    wire = load_file(fresh_out / "model.safetensors")[owner + ".wire_bytes"]
    member, = parse_fused(wire.numpy().tobytes())
    blob = inline_unit(fresh_out, member)
    blob_path = tmp_path / "embed.tessera"
    blob_path.write_bytes(blob)
    identity = export_serving.cached_input_identity(None, weight, key, None, export_serving.grid_for("BF16"), 1024)
    record = cached_unit.make_unit_record(blob, identity, filename=str(blob_path))
    manifest_v1 = {"schema": cached_unit.CACHE_SCHEMA, "source": source_identity(src), "units": {owner: record}}
    raw_v1 = json.dumps(manifest_v1, indent=2).encode()
    expected_raw_sha256 = hashlib.sha256(raw_v1).hexdigest()
    expected_canonical_sha256 = cached_unit._manifest_sha256(manifest_v1)

    cache = tmp_path / "manifest.json"
    cache.write_bytes(raw_v1)
    manifest_v2 = {"schema": cached_unit.CACHE_SCHEMA, "source": source_identity(src), "units": {}}
    swapped = []
    real_open = os.open

    def swap_manifest(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if os.path.samestat(os.fstat(fd), cache.stat()):
            replacement = tmp_path / "manifest.replacement.json"
            replacement.write_text(json.dumps(manifest_v2))
            replacement.replace(cache)
            swapped.append(True)
        return fd

    monkeypatch.setattr(os, "open", swap_manifest)
    run_export(monkeypatch, src, part_out, plan, "--cached-units", cache,
               "--cached-units-sha256", expected_raw_sha256,
               "--partition", "0/1", "--partition-runtime-image", "tessera/test@sha256:" + "0" * 64)
    assert swapped == [True]
    part_manifest = json.loads((part_out / export_serving.WIRE_MANIFEST_NAME).read_text())
    options = part_manifest["export_partition"]["identity"]["options"]
    assert options["cached_units_sha256"] == expected_raw_sha256
    assert options["cached_units_trust"] == "pinned"
    assert part_manifest["cached_units"]["manifest_sha256"] == expected_canonical_sha256
    assert part_manifest["cached_units"]["manifest_raw_sha256"] == expected_raw_sha256
    assert part_manifest["cached_units"]["manifest_trust"] == "pinned"

    fifo = tmp_path / "manifest.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular file"):
        cached_unit.read_manifest(fifo)


def test_cached_embedding_refuses_rank_one_diagonals(tmp_path, monkeypatch):
    owner = "model.embed_tokens"
    key = owner + ".weight"
    src = tmp_path / "source"
    src.mkdir()
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(18)).bfloat16()
    save_file({key: weight, "lm_head.weight": weight.flip([0])}, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(dict(architectures=["Qwen3ForCausalLM"], hidden_size=64,
                                                     vocab_size=96, tie_word_embeddings=False)))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({key: dict(grid="E2M1x2", q256=896), "lm_head.weight": "PASSTHROUGH"}))
    grid = export_serving.grid_for("E2M1x2")
    recipe = embedding_export.served_recipe(grid, 896)
    exported = embedding_export.encode_linear(weight.float(), grid=grid, q256=896, name=key,
        verify=True, with_diagonals=True, scale_refit=0, **embedding_export._recipe_kwargs(recipe))
    path = tmp_path / "diagonals.tessera"
    path.write_bytes(exported.blob)
    record = dict(file=str(path), blob_bytes=len(exported.blob),
                  blob_sha256=hashlib.sha256(exported.blob).hexdigest(),
                  identity=cached_unit.encoding_input_identity(weight, key, grid, 896))
    cache = tmp_path / "manifest.json"
    cache.write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA, source=source_identity(src), units={owner: record})))
    with pytest.raises(SystemExit, match="diagonals"):
        run_export(monkeypatch, src, tmp_path / "out", plan, "--cached-units", cache, "--no-verify")
