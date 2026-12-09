"""Source shards and merge outputs hash in parallel with the serial pass's result and refusals (tessera#499)."""
import hashlib
import json
import os
import struct
import threading

import pytest

from tessera import encoder_identity as ei
from tessera import checkpoint_identity
from tessera import serving_parts as parts

SHARDS = [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)]


def _source(tmp_path):
    """Four shards of distinct bytes, so a digest in the wrong slot cannot pass."""
    source = tmp_path / "source"
    source.mkdir()
    weight_map = {}
    for i, shard in enumerate(SHARDS):
        name = f"model.layers.{i}.norm.weight"
        header = json.dumps({name: {"dtype": "BF16", "shape": [i + 1],
                                    "data_offsets": [0, 2 * (i + 1)]}}).encode()
        payload = bytes([i + 1]) * (2 * (i + 1))
        (source / shard).write_bytes(struct.pack("<Q", len(header)) + header + payload)
        weight_map[name] = shard
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (source / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    return source


def _expected_files(source, chosen):
    return {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in chosen}


@pytest.mark.parametrize("shards", [None, [SHARDS[3], SHARDS[0], SHARDS[2]]])
def test_parallel_part_identity_is_the_serial_document(tmp_path, shards):
    source = _source(tmp_path)
    serial = parts.source_part_identity(source, shards, workers=1)
    chosen = sorted(shards) if shards is not None else SHARDS
    # Independent reference: each name's own bytes, in sorted-name order.
    assert serial["files"] == _expected_files(source, chosen)
    for workers in (None, 2, 4, 16):
        parallel = parts.source_part_identity(source, shards, workers=workers)
        assert list(parallel["files"]) == chosen
        assert parallel["files"] == _expected_files(source, chosen)
        # The manifest is json.dumps'd: key order is part of the bytes.
        assert json.dumps(parallel) == json.dumps(serial)


def test_sha256_files_returns_each_digest_in_its_path_slot(tmp_path):
    source = _source(tmp_path)
    paths = [source / name for name in SHARDS]
    expected = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    assert parts.sha256_files(paths, workers=4) == expected
    assert parts.sha256_files(list(reversed(paths)), workers=4) == list(reversed(expected))
    assert parts.sha256_files([], workers=4) == []


def test_default_workers_hash_concurrently_up_to_the_affinity(tmp_path, monkeypatch):
    source = _source(tmp_path)
    paths = [source / name for name in SHARDS]
    monkeypatch.setattr(checkpoint_identity.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    barrier = threading.Barrier(len(paths), timeout=30)
    real = parts.sha256_file

    def gated(path):
        barrier.wait()  # breaks, and raises, unless all four run at once
        return real(path)

    monkeypatch.setattr(checkpoint_identity, "sha256_file", gated)
    assert parts.sha256_files(paths) == [real(p) for p in paths]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root reads a mode-000 file")
@pytest.mark.parametrize("workers", [1, 4])
def test_unreadable_shard_refuses_with_the_serial_exception(tmp_path, monkeypatch, workers):
    source = _source(tmp_path)
    inventory = parts.source_inventory(source)
    # The inventory reads shard headers first; hold it so the refusal is the hash's.
    monkeypatch.setattr(checkpoint_identity, "source_inventory", lambda _source: inventory)
    for name in (SHARDS[3], SHARDS[1]):
        (source / name).chmod(0)
    try:
        with pytest.raises(PermissionError) as refused:
            parts.source_part_identity(source, workers=workers)
    finally:
        for name in SHARDS:
            (source / name).chmod(0o644)
    # The first unreadable shard in sorted order, as the serial pass raised it.
    assert refused.value.filename == str(source / SHARDS[1])


def test_encoder_fixture_id_built_on_a_helper_thread_is_the_same_id(monkeypatch):
    # The fixture id encodes through tessera.export, which imports torch; the
    # rest of this module is bytes-only and stays in the pure lane.
    pytest.importorskip("torch")
    first = ei.encoder_fixture_id()
    monkeypatch.setattr(ei, "_MEMO", [])
    seen = []
    helper = threading.Thread(target=lambda: seen.append(ei.encoder_fixture_id()))
    helper.start()
    helper.join()
    assert seen == [first]
    # The caller's thread now takes the helper's memo.
    assert ei.encoder_fixture_id() is seen[0]


NAMES = [f"model.layers.{n}.norm.weight" for n in range(4)] + ["lm_head.weight"]


def _tensor_file(path, names):
    header = {name: {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}
              for i, name in enumerate(names)}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0" * len(names))


def _fixture(tmp_path):
    """Two parts, each writing one output shard per owned tensor."""
    source = tmp_path / "source"
    source.mkdir()
    layout = {f"model-0000{i + 1}-of-00002.safetensors": held
              for i, held in enumerate((NAMES[:3], NAMES[3:]))}
    for shard, held in layout.items():
        _tensor_file(source / shard, held)
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: shard for shard, held in layout.items() for name in held}}))
    (source / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    inventory = parts.source_inventory(source)
    shared = {"code_sha256": "a" * 64, "runtime_image": "test/image@sha256:" + "b" * 64,
              "options": {"plan": {}}}
    paths = []
    for rank in range(2):
        path = tmp_path / f"part{rank}"
        path.mkdir()
        owned = [name for name in NAMES if parts.partition_owner(name, 2) == rank]
        files = {name: f"out-{i}.safetensors" for i, name in enumerate(owned)}
        for name, filename in files.items():
            _tensor_file(path / filename, [name])
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
        config = {"architectures": ["Example"], "quantization_config": {
            "quant_method": "tessera", "format": "mixed-precision", "config_groups": {},
            "ignore": [name.removesuffix(".weight") for name in owned]}}
        (path / "tessera_part_config.json").write_text(json.dumps(config))
        identity = {"source": parts.source_part_identity(source, {inventory[n] for n in owned}),
                    **shared}
        manifest = {"source": str(source), "git": "abc", "modules": {}, "requires_lanes": [],
                    "totals": {"passthrough_bytes": 2 * len(owned)},
                    "routed_moe": {"quantized_stacks": [], "modules": [],
                                   "packed_source_tensors": 0, "unpacked_source_tensors": 0,
                                   "quantized_source_tensors": 0, "quantized_logical_units": 0},
                    "export_partition": {"schema": parts.SCHEMA, "index": rank, "count": 2,
                        "identity": identity, "source_tensors": owned,
                        "output_sha256": {f: parts.sha256_file(path / f) for f in files.values()}}}
        (path / "tessera_serving_manifest.json").write_text(json.dumps(manifest))
        paths.append(path)
    return source, paths


def _record_threads(monkeypatch):
    seen = []
    real = parts.sha256_file

    def recorded(path):
        seen.append((threading.current_thread().name, path.name))
        return real(path)

    monkeypatch.setattr(checkpoint_identity, "sha256_file", recorded)
    return seen


def _merged(out):
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())
            if p.name != "tessera_serving_manifest.json"}


def test_parallel_merge_writes_the_serial_merge(tmp_path, monkeypatch):
    source, paths = _fixture(tmp_path)
    monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: 1)
    parts.merge_serving_parts(paths, tmp_path / "serial", source)
    monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: 4)
    seen = _record_threads(monkeypatch)
    parts.merge_serving_parts(paths, tmp_path / "parallel", source)
    assert _merged(tmp_path / "parallel") == _merged(tmp_path / "serial")
    output_hashes = sorted(name for thread, name in seen if thread.startswith("output-sha256"))
    assert output_hashes == sorted(["out-0.safetensors", "out-1.safetensors", "out-2.safetensors",
                                    "out-0.safetensors", "out-1.safetensors"])


@pytest.mark.parametrize("workers", [1, 4])
def test_mismatching_output_shard_is_refused_by_name(tmp_path, monkeypatch, workers):
    source, paths = _fixture(tmp_path)
    monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: workers)
    seen = _record_threads(monkeypatch)
    # Part 1 holds out-0 and out-1; corrupt both, the later one first.
    for filename in ("out-1.safetensors", "out-0.safetensors"):
        with (paths[1] / filename).open("ab") as handle:
            handle.write(b"changed")
    out = tmp_path / "merged"
    with pytest.raises(ValueError) as refused:
        parts.merge_serving_parts(paths, out, source)
    # The first mismatching shard in sorted order, in the first failing part.
    assert str(refused.value) == "partition 1: output sha256 mismatch: out-0.safetensors"
    assert not out.exists()
    if workers > 1:
        assert any(thread.startswith("output-sha256") for thread, _ in seen)


def test_earlier_part_check_refuses_before_a_later_part_mismatch(tmp_path, monkeypatch):
    source, paths = _fixture(tmp_path)
    monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: 4)
    with (paths[1] / "out-0.safetensors").open("ab") as handle:
        handle.write(b"changed")
    manifest_path = paths[0] / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["export_partition"]["output_sha256"]["out-2.safetensors"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as refused:
        parts.merge_serving_parts(paths, tmp_path / "merged", source)
    assert str(refused.value) == "partition 0: output sha256 mismatch: out-2.safetensors"


def test_a_later_unreadable_shard_does_not_preempt_an_earlier_refusal(tmp_path, monkeypatch):
    source, paths = _fixture(tmp_path)
    monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: 4)
    (paths[1] / "out-1.safetensors").unlink()
    manifest_path = paths[0] / "tessera_serving_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["export_partition"]["output_sha256"]["out-9.safetensors"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    # Serially, part 0's coverage check refuses before part 1's shard is opened.
    with pytest.raises(ValueError, match="^partition 0: output sha256 coverage disagrees with index$"):
        parts.merge_serving_parts(paths, tmp_path / "merged", source)


def test_missing_output_shard_raises_the_serial_exception(tmp_path, monkeypatch):
    source, paths = _fixture(tmp_path)
    (paths[1] / "out-1.safetensors").unlink()
    raised = {}
    for workers in (1, 4):
        monkeypatch.setattr(checkpoint_identity, "_affinity_cpus", lambda: workers)
        with pytest.raises(OSError) as refused:
            parts.merge_serving_parts(paths, tmp_path / f"merged-{workers}", source)
        raised[workers] = (type(refused.value), refused.value.filename)
    assert raised[4] == raised[1] == (FileNotFoundError, str(paths[1] / "out-1.safetensors"))
