"""Exercise the dense handoff across independent exporter processes."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys

import pytest

from _serving_wire import inline_unit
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
from functools import lru_cache, partial
import os
from pathlib import Path
import sys
import time

import torch

from tessera import encoder_identity, export_serving as exporter, linear_encoding
from tessera.fixture_build import building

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
        replace = Path.replace
        def interrupted(path, target):
            if path.name == ".manifest.json.partial":
                os._exit(17)
            return replace(path, target)
        Path.replace = interrupted
elif phase in ("pack", "probe-fixture"):
    fixture_encodes = []
    cases = {case.label: case for case in encoder_identity.fixtures()}

    @lru_cache
    def expected_weight(name):
        return cases[name].inputs()[0]

    def fixture_weight(weight, name, grid, q256):
        case = cases.get(name)
        if case is None or grid != case.grid or q256 != case.q256 or weight.device.type != "cpu":
            return False
        expected = expected_weight(name)
        return weight.dtype == expected.dtype and torch.equal(weight, expected)

    def fixtures_only(encode, *, batch=False):
        def checked(weights, **kwargs):
            names = kwargs.get("names") if batch else [kwargs.get("name")]
            units = weights if batch else [weights]
            if (not building() or not names or len(names) != 1 or len(units) != 1
                    or not fixture_weight(units[0], names[0], kwargs.get("grid"), kwargs.get("q256"))):
                raise AssertionError("cached pack attempted a checkpoint encode")
            fixture_encodes.append(encode)
            return encode(weights, **kwargs)
        return checked
    exporter.encode_linear_planes = forbidden
    exporter.encode_linears_planes = forbidden
    if phase == "probe-fixture":
        from tessera.fixture_build import fixture_build

        case = next(case for case in cases.values() if case.covers_wire)
        checkpoint = torch.zeros_like(expected_weight(case.label))
        single = fixtures_only(lambda weight, **kwargs: None)
        batch = fixtures_only(lambda weights, **kwargs: None, batch=True)
        with fixture_build():
            for encode, weights, names in (
                (single, checkpoint, {"name": case.label}),
                (batch, [checkpoint], {"names": [case.label]}),
            ):
                try:
                    encode(weights, grid=case.grid, q256=case.q256, **names)
                except AssertionError as error:
                    assert "checkpoint encode" in str(error)
                else:
                    raise AssertionError("accepted a checkpoint tensor under a fixture label")
        sys.exit(0)
    linear_encoding.encode_linear_planes = fixtures_only(linear_encoding.encode_linear_planes)
    linear_encoding.encode_linears_planes = fixtures_only(linear_encoding.encode_linears_planes, batch=True)
elif phase.startswith("pack-race-"):
    mine = phase.removeprefix("pack-race-")
    other = "1" if mine == "0" else "0"
    output = Path(sys.argv[2])
    mkdir = Path.mkdir

    def arrive(path, *args, **kwargs):
        if path == output:
            (output.parent / ("ready-" + mine)).touch()
            deadline = time.monotonic() + 60
            while not (output.parent / ("ready-" + other)).exists():
                if time.monotonic() >= deadline:
                    raise AssertionError("second packer did not reach the directory claim")
                time.sleep(0.01)
        return mkdir(path, *args, **kwargs)

    Path.mkdir = arrive
exporter.main()
if phase == "pack":
    assert fixture_encodes, "expected CPU encoder identity fixtures"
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
    result = _run("produce-interrupt", src, bundle, plan, "--encode-dense-only",
                  *calibration, *digest_cache)
    assert result.returncode == 17, result.stdout + result.stderr
    assert (bundle / "unit-0.tessera").is_file()
    assert (bundle / "unit-1.tessera").is_file()
    assert (bundle / ".manifest.json.partial").is_file()
    assert not (bundle / "manifest.json").exists()
    interrupted = bundle.rename(tmp_path / "interrupted")
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected exporter phase")

    # The pack below stays a separate process: it reads this producer's bundle and digest cache.
    with monkeypatch.context() as producer:
        for name in ("CachedExpertIntake", "packed_expert_weight", "pack_fused", "save_serving_shard"):
            producer.setattr(export_serving, name, unexpected)
        producer.setattr(export_serving, "encode_linear_planes",
                         partial(export_serving.encode_linear_planes, scale_refit=0))
        producer.setattr(export_serving, "output_partitions", lambda census, module: [64, 64])
        producer.setattr(sys, "argv", ["export", *_args(src, bundle, plan, "--encode-dense-only",
                                                         *calibration, *digest_cache)])
        export_serving.main()
        # A release dense cache binds the dense unit's H by content (tessera#3157).
        producer.setattr(sys, "argv", ["export", *_args(src, tmp_path / "release-dense", plan, "--encode-dense-only",
                                                         *calibration, *digest_cache, "--verify-digests")])
        export_serving.main()
    manifest_path = bundle / "manifest.json"
    original_manifest = manifest_path.read_text()
    records = _read(manifest_path)["units"]
    assert len(records) == 2
    assert not (bundle / "model.safetensors").exists()

    baseline = tmp_path / "baseline"
    with monkeypatch.context() as fixture:
        fixture.setattr(sys, "argv", ["export", *_args(src, baseline, plan, *calibration)])
        fixture.setattr(export_serving, "encode_linear_planes",
                        partial(export_serving.encode_linear_planes, scale_refit=0))
        fixture.setattr(export_serving, "output_partitions", lambda census, module: [64, 64])
        export_serving.main()
    baseline_tensors = load_file(baseline / "model.safetensors")
    projection = export_serving.project_expert_plan(
        {name: list(tensor.shape) for name, tensor in tensors.items()}, config, {stack: recipe})
    experts = tmp_path / "experts"
    experts.mkdir()
    activation = ActivationSource.from_capture(hessian, refit_objective="plain")
    original = {}
    for index, unit in enumerate(projection["stacks"][stack]["units"]):
        name = unit["tensor"].removesuffix(".weight")
        member, = parse_fused(baseline_tensors[unit["wire"]].numpy().tobytes())
        blob = inline_unit(baseline, member)
        identity = cached_unit.unit_input_identity(
            tensors[unit["source_tensor"]], unit, E4M3_GRID, 1024, activation=activation)
        filename = f"{index}.tessera"
        (experts / filename).write_bytes(blob)
        original[name] = cached_unit.make_unit_record(blob, identity, filename=filename)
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

    refuse("incomplete", "manifest.json", interrupted / "manifest.json", FileNotFoundError)
    refuse("unpublished", "published manifest.json", interrupted / ".manifest.json.partial")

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
    # The default dense cache names H by dtype, shape and size and binds its capture by
    # provenance (tessera#3157): a changed H of one capture is refused by the caches that
    # bind H content, the sha256 expert cache and a release dense cache.
    hessians[f"{stack}.0.w1"][0, 0] *= 2
    torch.save({"H": hessians, "provenance": provenance}, hessian)
    refuse("changed-calibration", "calibration identity mismatch")
    hessian.write_bytes(hessian_bytes)
    changed = torch.load(hessian)
    changed["H"][dense.removesuffix(".weight")][0, 0] *= 2
    torch.save(changed, hessian)
    refuse("changed-dense-calibration", "calibration identity mismatch", tmp_path / "release-dense" / "manifest.json")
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


def _dense_source(root, patch, weights=None):
    src = root / "source"
    src.mkdir()
    weights = weights or {"model.layers.0.feed_forward.w2.weight":
                          torch.randn(128, 128, generator=torch.Generator().manual_seed(1467))}
    tensors = {**{name: weight.bfloat16() for name, weight in weights.items()},
               "model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16)}
    save_file(tensors, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps({"architectures": ["Lfm2MoeForCausalLM"],
                                                 "hidden_size": 128}))
    (src / "tokenizer.json").write_text('{"version": "1"}')
    plan = root / "plan.json"
    plan.write_text(json.dumps({name: {"grid": "E4M3", "q256": 1024} for name in weights}))
    patch.setattr(export_serving, "output_partitions", lambda census, module: [64, 64])
    patch.setattr(export_serving, "encode_linear_planes",
                  partial(export_serving.encode_linear_planes, scale_refit=0))

    def run(output, *flags):
        patch.setattr(sys, "argv", ["export", *_args(src, output, plan, *flags)])
        export_serving.main()

    return src, tensors, run


@pytest.fixture
def dense_only(tmp_path, monkeypatch):
    return _dense_source(tmp_path, monkeypatch)


def _dense_bundle(root, partitions, *flags):
    """The bundle of a byte-identical ``dense_only`` source. It binds content digests and relative files only."""
    with pytest.MonkeyPatch.context() as patch:
        _, _, run = _dense_source(root, patch)
        patch.setattr(export_serving, "output_partitions", lambda census, module: partitions)
        run(root / "dense", "--encode-dense-only", *flags)
    return root / "dense"


@pytest.fixture(scope="module")
def dense_bundle(tmp_path_factory):
    return _dense_bundle(tmp_path_factory.mktemp("bundle"), [64, 64])


@pytest.fixture(scope="module")
def release_dense_bundle(tmp_path_factory):
    return _dense_bundle(tmp_path_factory.mktemp("release_bundle"), [64, 64], "--verify-digests")


@pytest.fixture(scope="module")
def dense_bundle_128(tmp_path_factory):
    return _dense_bundle(tmp_path_factory.mktemp("bundle_128"), [128])


@pytest.mark.parametrize("change", ["swap", "config", "auxiliary", "shard"])
def test_dense_cache_refuses_a_changed_binding(tmp_path, monkeypatch, dense_only, dense_bundle, change):
    src, tensors, run = dense_only
    bundle = copytree(dense_bundle, tmp_path / "dense")
    manifest = bundle / "manifest.json"
    match = "source checkpoint identity mismatch|source changed"
    if change == "swap":
        document = _read(manifest)
        first, second = document["units"].values()
        for field in ("file", "blob_bytes", "blob_sha256"):
            first[field], second[field] = second[field], first[field]
        manifest.write_text(json.dumps(document))
        match = "wire unit_id"
    elif change == "config":
        config = src / "config.json"
        original = config.read_bytes()
        config.write_text(json.dumps(dict(json.loads(original), review_marker="changed")))
        quantizable = export_serving.quantizable

        def restore_config(*args, **kwargs):
            config.write_bytes(original)
            return quantizable(*args, **kwargs)

        monkeypatch.setattr(export_serving, "quantizable", restore_config)
    else:
        bind = cached_unit.CachedUnitBundle

        def bind_then_change(*args, **kwargs):
            accepted = bind(*args, **kwargs)
            if change == "auxiliary":
                (src / "tokenizer.json").write_text('{"version": "2"}')
            else:
                tensors["model.layers.0.input_layernorm.weight"].zero_()
                staging = tmp_path / "updated.safetensors"
                save_file(tensors, staging)
                staging.replace(src / "model.safetensors")
            return accepted

        monkeypatch.setattr(cached_unit, "CachedUnitBundle", bind_then_change)

    output = tmp_path / "packed"
    with pytest.raises(ValueError, match=match):
        run(output, "--dense-cache", manifest)
    assert not (output / "config.json").exists()
    assert not (output / "tessera_serving_manifest.json").exists()
    if change == "swap":
        blob = (bundle / first["file"]).read_bytes()
        with pytest.raises(ValueError, match=match):
            cached_unit.make_unit_record(blob, first["identity"], filename=first["file"])


def test_dense_cache_syncs_new_ancestors(tmp_path, monkeypatch, dense_only):
    _, _, run = dense_only
    synced = set()
    fsync = os.fsync

    def track(fd):
        status = os.fstat(fd)
        synced.add((status.st_dev, status.st_ino))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", track)
    output = tmp_path / "new" / "nested" / "dense"
    run(output, "--encode-dense-only")
    assert (output / "manifest.json").is_file()
    for path in (output, output.parent, output.parent.parent, tmp_path):
        status = path.stat()
        assert (status.st_dev, status.st_ino) in synced, path


def test_dense_cache_binds_the_planned_index(tmp_path, monkeypatch, dense_only):
    src, tensors, run = dense_only
    shard = "model.safetensors"
    other = "other.safetensors"
    save_file(tensors, src / other)
    index = src / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard)}))
    bundle = tmp_path / "dense"
    run(bundle, "--encode-dense-only")
    read_text = Path.read_text
    swapped = False

    def read_index(path, *args, **kwargs):
        nonlocal swapped
        if path == index and not swapped:
            swapped = True
            return json.dumps({"weight_map": dict.fromkeys(tensors, other)})
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_index)
    output = tmp_path / "packed"
    with pytest.raises(ValueError, match="source inventory differs"):
        run(output, "--dense-cache", bundle / "manifest.json")
    assert not (output / "config.json").exists()


def _swap_the_staged_shard(tmp_path, monkeypatch, dense_only, bundle, *flags):
    """Pack ``bundle`` while the first open of the source shard after binding reads a replacement."""
    src, tensors, run = dense_only
    bundle = copytree(bundle, tmp_path / "dense")
    shard = src / "model.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    tensors["model.layers.0.input_layernorm.weight"].zero_()
    save_file(tensors, replacement)
    bind = cached_unit.CachedUnitBundle
    open_shard = export_serving.safe_open
    open_path = Path.open
    swap = False

    def after_binding(*args, **kwargs):
        nonlocal swap
        accepted = bind(*args, **kwargs)
        swap = True
        return accepted

    def opened(path):
        nonlocal swap
        if swap and Path(path) == shard:
            swap = False
            return replacement
        return Path(path)

    monkeypatch.setattr(cached_unit, "CachedUnitBundle", after_binding)
    monkeypatch.setattr(export_serving, "safe_open",
                        lambda path, **kwargs: open_shard(str(opened(path)), **kwargs))
    monkeypatch.setattr(Path, "open", lambda path, *args, **kwargs: open_path(opened(path), *args, **kwargs))
    output = tmp_path / "packed"
    try:
        run(output, "--dense-cache", bundle / "manifest.json", *flags)
    finally:
        assert not (output / "config.json").exists()


def test_dense_cache_verifies_the_shard_it_opens(tmp_path, monkeypatch, dense_only, release_dense_bundle):
    """A release hashes the staged descriptor again (tessera#3157 keeps it)."""
    with pytest.raises(ValueError, match="source shard digest mismatch"):
        _swap_the_staged_shard(tmp_path, monkeypatch, dense_only, release_dense_bundle, "--verify-digests")


def test_a_sha256_cache_without_the_flag_stages_the_hashed_file(tmp_path, monkeypatch, dense_only,
                                                                release_dense_bundle):
    """tessera#3157: no second read, but the staged descriptor must be the file the source pass hashed."""
    with pytest.raises(ValueError, match="source shard identity mismatch"):
        _swap_the_staged_shard(tmp_path, monkeypatch, dense_only, release_dense_bundle)


def test_a_size_cache_refuses_a_swapped_shard_after_its_last_read(tmp_path, monkeypatch, dense_only, dense_bundle):
    """tessera#3157: a size-bound run stages against the file identity it stamped, so a
    same-size replacement is refused."""
    with pytest.raises(ValueError, match="source shard identity mismatch"):
        _swap_the_staged_shard(tmp_path, monkeypatch, dense_only, dense_bundle)


def test_cached_export_reads_the_source_shard_itself(tmp_path, monkeypatch, dense_only):
    src, _, run = dense_only
    source = os.stat(src / "model.safetensors")
    opened = []
    open_shard = export_serving.safe_open

    def observed(path, **kwargs):
        opened.append((os.stat(path).st_dev, os.stat(path).st_ino))
        return open_shard(path, **kwargs)

    monkeypatch.setattr(export_serving, "safe_open", observed)
    run(tmp_path / "dense", "--encode-dense-only")
    assert opened and set(opened) == {(source.st_dev, source.st_ino)}


def _source_shards(tmp_path, monkeypatch, count=3, fail_first=()):
    """``count`` one-tensor shards, a staging spy, and a read error for each stage named in ``fail_first``."""
    import errno
    import hashlib
    import threading

    src = tmp_path / "src"
    src.mkdir()
    names = [f"model-{index}.safetensors" for index in range(count)]
    for index, name in enumerate(names):
        save_file({"w": torch.full((4,), float(index))}, src / name)
    digests = {name: hashlib.sha256((src / name).read_bytes()).hexdigest() for name in names}
    started = {name: threading.Event() for name in names}
    failing = list(fail_first)
    stage = export_serving.VerifiedShards._stage

    def observed(self, shard):
        started.get(shard, threading.Event()).set()
        if shard in failing:
            failing.remove(shard)
            raise OSError(errno.EIO, "Input/output error")
        return stage(self, shard)

    monkeypatch.setattr(export_serving.VerifiedShards, "_stage", observed)
    return src, names, digests, started


def _verified(src, names, stamps, ahead_bytes, order=None, **kwargs):
    return export_serving.VerifiedShards(src, stamps, dict.fromkeys(names, {"w": (4,)}),
                                         order=names if order is None else order, ahead_bytes=ahead_bytes,
                                         **kwargs)


@pytest.mark.parametrize("change", ["in_place", "rename"])
def test_a_source_that_moves_after_its_hash_is_refused(tmp_path, monkeypatch, change):
    src, names, digests, _started = _source_shards(tmp_path, monkeypatch, count=1)
    shard = src / names[0]
    os.utime(shard, ns=(10**18, 10**18))  # an old mtime, so a later write cannot share its clock tick
    verified = _verified(src, names, digests, 0)
    try:
        with verified.open(names[0]) as handle:
            if change == "in_place":
                with shard.open("r+b") as source:
                    source.seek(-1, os.SEEK_END)
                    last = source.read(1)[0]
                    source.seek(-1, os.SEEK_END)
                    source.write(bytes([last ^ 1]))
            else:
                save_file({"w": torch.full((4,), 9.0)}, tmp_path / "replacement.safetensors")
                (tmp_path / "replacement.safetensors").replace(shard)
                assert handle.get_tensor("w").tolist() == [0.0] * 4
        with pytest.raises(ValueError, match=f"source changed during export: {shard}"):
            verified.discard(names[0])
    finally:
        verified.close()


def test_the_next_shards_stage_while_one_is_in_use(tmp_path, monkeypatch):
    src, names, digests, started = _source_shards(tmp_path, monkeypatch)
    verified = _verified(src, names, digests, (src / names[1]).stat().st_size)
    try:
        with verified.open(names[0]) as handle:
            assert started[names[1]].wait(60) and not started[names[2]].is_set()
            assert handle.get_tensor("w").tolist() == [0.0] * 4
        save_file({"w": torch.full((4,), 9.0)}, src / names[2])
        with verified.open(names[1]) as handle:
            assert handle.get_tensor("w").tolist() == [1.0] * 4
        with pytest.raises(ValueError, match=f"source shard digest mismatch for {names[2]}"):
            verified.open(names[2])
    finally:
        verified.close()


def test_staging_ahead_stays_in_its_window(tmp_path, monkeypatch):
    src, names, digests, _started = _source_shards(tmp_path, monkeypatch)
    verified = _verified(src, names, digests, (src / names[1]).stat().st_size - 1)
    submit, submitted = verified._pool.submit, []
    verified._pool.submit = lambda stage, shard: (submitted.append(shard), submit(stage, shard))[1]
    try:
        with verified.open(names[0]) as handle:
            assert handle.get_tensor("w").tolist() == [0.0] * 4
        assert submitted == [names[0]]
    finally:
        verified.close()


def test_a_failed_stage_is_never_kept(tmp_path, monkeypatch):
    # The stage ahead and the first open both meet a read error; the open after
    # it stages the shard.
    src, names, digests, started = _source_shards(
        tmp_path, monkeypatch, fail_first=["model-1.safetensors"] * 2)
    verified = _verified(src, names, digests, (src / names[1]).stat().st_size)
    try:
        verified.open(names[0]).__exit__(None, None, None)
        assert started[names[1]].wait(60)
        with pytest.raises(OSError, match="Input/output error"):
            verified.open(names[1])
        with verified.open(names[1]) as handle:
            assert handle.get_tensor("w").tolist() == [1.0] * 4
    finally:
        verified.close()


def test_a_missing_shard_refuses_at_its_own_open(tmp_path, monkeypatch):
    src, names, digests, _started = _source_shards(tmp_path, monkeypatch, count=2)
    order = [names[0], "model-gone.safetensors", names[1]]
    verified = _verified(src, names, digests, 1 << 30, order=order)
    try:
        with verified.open(names[0]) as handle:
            assert handle.get_tensor("w").tolist() == [0.0] * 4
        with pytest.raises(FileNotFoundError):
            verified.open(order[1])
    finally:
        verified.close()


def test_staging_binds_the_stamp_and_hashes_no_payload(tmp_path, monkeypatch):
    """tessera#3157: an inherited sha256 run stages against the file identity that its source
    pass hashed, and reads only the header."""
    import types

    src, names, _digests, _started = _source_shards(tmp_path, monkeypatch, count=1)
    stamps = {names[0]: export_serving._file_identity(os.stat(src / names[0]))}

    def refuse(*args):
        raise AssertionError("staging hashed a source shard")

    monkeypatch.setattr(export_serving, "hashlib", types.SimpleNamespace(sha256=refuse))
    verified = _verified(src, names, stamps, 0, stamp=export_serving._identity_stamp)
    try:
        with verified.open(names[0]) as handle:
            assert handle.get_tensor("w").tolist() == [0.0] * 4
        verified.finish(names[0])
    finally:
        verified.close()


@pytest.mark.parametrize("change", ["grown", "truncated", "reshaped"])
def test_identity_staging_refuses_a_shard_rewritten_after_its_stamp(tmp_path, monkeypatch, change):
    """tessera#3157: a run that is not a release stages every shard against the file
    identity it stamped, so a rewrite of any size is refused."""
    src, names, _digests, _started = _source_shards(tmp_path, monkeypatch, count=1)
    shard = src / names[0]
    os.utime(shard, ns=(10**18, 10**18))  # an old mtime, so the rewrite cannot share its clock tick
    stamps = {names[0]: export_serving._file_identity(os.stat(shard))}
    raw = shard.read_bytes()
    if change == "reshaped":
        save_file({"w": torch.zeros(2, 2)}, shard)
    else:
        shard.write_bytes(raw + b"\0" if change == "grown" else raw[:-1])
    verified = _verified(src, names, stamps, 0, stamp=export_serving._identity_stamp)
    try:
        with pytest.raises(ValueError, match="source changed during export|geometry differs from planning"):
            verified.open(names[0])
    finally:
        verified.close()


def test_identity_staging_accepts_the_shard_it_stamped(tmp_path, monkeypatch):
    src, names, _digests, _started = _source_shards(tmp_path, monkeypatch, count=2)
    stamps = {name: export_serving._file_identity(os.stat(src / name)) for name in names}
    verified = _verified(src, names, stamps, 1 << 20, stamp=export_serving._identity_stamp)
    try:
        for index, name in enumerate(names):
            with verified.open(name) as handle:
                assert handle.get_tensor("w").tolist() == [float(index)] * 4
            verified.finish(name)
    finally:
        verified.close()


def test_the_shard_writer_overlaps_and_holds_at_most_two_payloads(tmp_path, monkeypatch):
    """tessera#3157: the loop runs on while a shard is written, and a third waits for the first."""
    import threading
    import weakref

    entered = [threading.Event() for _ in range(3)]
    release = [threading.Event() for _ in range(3)]
    log, refs = [], []

    def save(payload, destination):
        index = int(destination.name.split(".")[0])
        entered[index].set()
        assert release[index].wait(60)
        save_file(payload, destination)
        log.append(f"saved {index}")

    def payload(index):
        value = torch.full((4,), float(index))
        refs.append(weakref.ref(value))
        return {"w": value}

    monkeypatch.setattr(export_serving, "save_serving_shard", save)
    with export_serving.AsyncShardWriter(max_in_flight=2) as writer:
        writer.submit(payload(0), tmp_path / "0.safetensors")
        writer.submit(payload(1), tmp_path / "1.safetensors")
        assert entered[0].wait(60)
        third = threading.Thread(target=lambda: (writer.submit(payload(2), tmp_path / "2.safetensors"),
                                                 log.append("submitted 2")))
        third.start()
        release[0].set()
        assert entered[1].wait(60)
        third.join(60)
        assert not third.is_alive()
        assert refs[0]() is None  # the written payload is released, not held to the end
        release[1].set()
        release[2].set()
    assert log.index("saved 0") < log.index("submitted 2")
    assert [load_file(tmp_path / f"{index}.safetensors")["w"].tolist() for index in range(3)] == [
        [float(index)] * 4 for index in range(3)]
    assert [ref() for ref in refs] == [None] * 3
    assert writer.written == {tmp_path / f"{index}.safetensors": ((tmp_path / f"{index}.safetensors").stat().st_size, None)
                              for index in range(3)}


def test_a_failed_shard_write_refuses_the_next_submit_and_the_flush(tmp_path, monkeypatch):
    import errno

    def save(payload, destination):
        if destination.name == "0.safetensors":
            raise OSError(errno.ENOSPC, "No space left on device")
        save_file(payload, destination)

    monkeypatch.setattr(export_serving, "save_serving_shard", save)
    with pytest.raises(OSError, match="No space left on device"):
        with export_serving.AsyncShardWriter(max_in_flight=1) as writer:
            writer.submit({"w": torch.zeros(4)}, tmp_path / "0.safetensors")
            writer.submit({"w": torch.zeros(4)}, tmp_path / "1.safetensors")
    assert not (tmp_path / "1.safetensors").exists()
    with pytest.raises(OSError, match="No space left on device"):
        with export_serving.AsyncShardWriter() as writer:
            writer.submit({"w": torch.zeros(4)}, tmp_path / "0.safetensors")
            writer.flush()


def test_a_release_shard_writer_hashes_the_shard_it_wrote(tmp_path):
    import hashlib

    with export_serving.AsyncShardWriter(sha256=True) as writer:
        writer.submit({"w": torch.ones(4)}, tmp_path / "model.safetensors")
    raw = (tmp_path / "model.safetensors").read_bytes()
    assert writer.written == {tmp_path / "model.safetensors": (len(raw), hashlib.sha256(raw).hexdigest())}


def test_an_export_writes_shards_off_its_main_thread_and_publishes_nothing_after_a_failed_write(
        tmp_path, monkeypatch, dense_only):
    import errno
    import threading

    _, _, run = dense_only
    on_main, save = [], export_serving.save_serving_shard

    def observed(payload, destination):
        on_main.append(threading.current_thread() is threading.main_thread())
        return save(payload, destination)

    monkeypatch.setattr(export_serving, "save_serving_shard", observed)
    run(tmp_path / "out")
    assert on_main == [False]

    def failed(payload, destination):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(export_serving, "save_serving_shard", failed)
    with pytest.raises(OSError, match="Input/output error"):
        run(tmp_path / "failed")
    assert not [name for name in ("model.safetensors.index.json", "tessera_serving_manifest.json", "config.json")
                if (tmp_path / "failed" / name).exists()]


def test_a_dense_cache_takes_the_digest_mode_of_its_export(tmp_path, monkeypatch, dense_only):
    """Only a release cache hashes the checkpoint tensors (tessera#3157)."""
    from tessera import tensor_digest

    _, _, run = dense_only
    cached_unit.encoder_fixture_id()  # Finish the fixture's Hessian digest before observing the checkpoint.

    def refuse(value):
        raise AssertionError("an internal export digested a tensor")

    with monkeypatch.context() as patch:
        patch.setattr(tensor_digest, "digest_host_tensor", refuse)
        run(tmp_path / "fast", "--encode-dense-only")
        run(tmp_path / "fast-packed", "--dense-cache", tmp_path / "fast" / "manifest.json")
    fast = _read(tmp_path / "fast" / "manifest.json")
    assert fast["source"]["file_digest"] == "st_size"
    assert {r["identity"]["source"]["algorithm"] for r in fast["units"].values()} == {tensor_digest.FAST_ALGORITHM}
    with pytest.raises(SystemExit, match="--verify-digests.*binds its source by size"):
        run(tmp_path / "refused", "--dense-cache", tmp_path / "fast" / "manifest.json", "--verify-digests")
    run(tmp_path / "release", "--encode-dense-only", "--verify-digests")
    release = _read(tmp_path / "release" / "manifest.json")
    assert "file_digest" not in release["source"]
    assert {r["identity"]["source"]["algorithm"] for r in release["units"].values()} == {tensor_digest.ALGORITHM}
    run(tmp_path / "release-packed", "--dense-cache", tmp_path / "release" / "manifest.json")
    assert ((tmp_path / "release-packed" / "model.safetensors").read_bytes()
            == (tmp_path / "fast-packed" / "model.safetensors").read_bytes())


def _staged_stamps(monkeypatch):
    """``(shard, stamp kind)`` of every shard a VerifiedShards stages."""
    staged, stage = [], export_serving.VerifiedShards._stage

    def observed(self, shard):
        staged.append((shard, export_serving._STAMP_KIND[self.stamp]))
        return stage(self, shard)

    monkeypatch.setattr(export_serving.VerifiedShards, "_stage", observed)
    return staged


def test_a_whole_release_export_hashes_the_shard_it_serves_and_states_its_digests(tmp_path, monkeypatch, dense_only):
    """tessera#3157 R2: an uncached whole release reads each source shard through a hashed
    descriptor, and its manifest states the source identity and each output's sha256."""
    import hashlib

    src, _, run = dense_only
    staged = _staged_stamps(monkeypatch)
    run(tmp_path / "out", "--verify-digests")
    assert staged == [("model.safetensors", "digest")]
    release = _read(tmp_path / "out" / "tessera_serving_manifest.json")["release"]
    assert release["source"] == source_identity(src)
    assert release["output_sha256"] == {
        "model.safetensors": hashlib.sha256((tmp_path / "out" / "model.safetensors").read_bytes()).hexdigest()}


def test_a_cached_whole_release_states_its_output_digests(tmp_path, monkeypatch, dense_only, release_dense_bundle):
    import hashlib

    src, _, run = dense_only
    staged = _staged_stamps(monkeypatch)
    run(tmp_path / "packed", "--dense-cache", release_dense_bundle / "manifest.json", "--verify-digests")
    assert staged == [("model.safetensors", "digest")]
    release = _read(tmp_path / "packed" / "tessera_serving_manifest.json")["release"]
    assert release["source"] == source_identity(src)
    assert release["output_sha256"] == {
        "model.safetensors": hashlib.sha256((tmp_path / "packed" / "model.safetensors").read_bytes()).hexdigest()}


def test_an_internal_whole_export_states_no_release(tmp_path, monkeypatch, dense_only, dense_bundle):
    _, _, run = dense_only
    run(tmp_path / "packed", "--dense-cache", dense_bundle / "manifest.json")
    assert "release" not in _read(tmp_path / "packed" / "tessera_serving_manifest.json")


def test_a_source_shard_is_released_only_after_its_outputs_are_written(tmp_path, monkeypatch, dense_only,
                                                                      dense_bundle):
    """tessera#3157 R2: the final check of a source shard runs after the shard writer has
    published every output that holds its tensors, never while a write is pending."""
    import threading

    _, _, run = dense_only
    finished, written_after_finish = [], []
    loop_done = threading.Event()
    finish, flush, save = (export_serving.VerifiedShards.finish, export_serving.AsyncShardWriter.flush,
                           export_serving.save_serving_shard)

    def observed_finish(self, shard):
        finished.append(shard)
        return finish(self, shard)

    def observed_flush(self):
        loop_done.set()
        return flush(self)

    def paused_save(payload, destination):
        assert loop_done.wait(60)  # the shard loop has moved past this shard
        if destination.name in finished:
            written_after_finish.append(destination.name)
        return save(payload, destination)

    monkeypatch.setattr(export_serving.VerifiedShards, "finish", observed_finish)
    monkeypatch.setattr(export_serving.AsyncShardWriter, "flush", observed_flush)
    monkeypatch.setattr(export_serving, "save_serving_shard", paused_save)
    run(tmp_path / "packed", "--dense-cache", dense_bundle / "manifest.json")
    assert finished == ["model.safetensors"] and written_after_finish == []


def test_a_dense_cache_manifest_that_is_not_an_object_is_refused_before_any_encode(tmp_path, monkeypatch,
                                                                                    dense_only):
    _, _, run = dense_only
    cache = tmp_path / "dense"
    cache.mkdir()
    (cache / "manifest.json").write_text("null")
    monkeypatch.setattr(export_serving, "encode_linear_planes",
                        lambda *args, **kwargs: pytest.fail("a refused dense cache fell through to an encode"))
    with pytest.raises(ValueError, match="--dense-cache requires a local dense role cache"):
        run(tmp_path / "packed", "--dense-cache", cache / "manifest.json")
    assert not (tmp_path / "packed" / "tessera_serving_manifest.json").exists()


class _Handle:
    def __exit__(self, *exc):
        return False


def test_cached_intake_refuses_in_task_order_across_shards():
    def open_shard(shard):
        if shard == "b":
            raise ValueError("shard b refused")
        return _Handle()

    def work(handle, shard, name, unit):
        if unit["tensor"] == "u1":
            raise ValueError("unit u1 refused")
        return unit["tensor"]

    tasks = [("a", "n", {"tensor": "u0"}), ("a", "n", {"tensor": "u1"}), ("b", "m", {"tensor": "u2"})]
    intake = export_serving.CachedExpertIntake(open_shard, tasks, work, threads=2, window_units=8,
                                               window_bytes=1 << 20, estimate=lambda unit: 1)
    try:
        intake.prime()
        assert intake.take(*tasks[0]) == "u0"
        with pytest.raises(ValueError, match="unit u1 refused"):
            intake.take(*tasks[1])
    finally:
        intake.close()


def test_a_shard_the_intake_cannot_open_yet_opens_at_its_own_take():
    opened = []

    def open_shard(shard):
        opened.append(shard)
        if opened == ["a", "b"]:
            raise OSError(28, "No space left on device")
        return _Handle()

    tasks = [("a", "n", {"tensor": "u0"}), ("a", "n", {"tensor": "u1"}), ("b", "m", {"tensor": "u2"})]
    intake = export_serving.CachedExpertIntake(open_shard, tasks, lambda handle, shard, name, unit: unit["tensor"],
                                               threads=2, window_units=8, window_bytes=1 << 20,
                                               estimate=lambda unit: 1)
    try:
        intake.prime()
        assert [intake.take(*task) for task in tasks] == ["u0", "u1", "u2"]
        assert opened == ["a", "b", "b"]
    finally:
        intake.close()


def test_only_one_cached_packer_can_claim_the_output(tmp_path, dense_only, dense_bundle):
    src, _, run = dense_only
    bundle = copytree(dense_bundle, tmp_path / "dense")
    output = tmp_path / "packed"
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(_run, f"pack-race-{index}", src, output,
                            tmp_path / "plan.json", "--dense-cache", bundle / "manifest.json")
                for index in range(2)]
        first, second = (job.result() for job in jobs)
    assert sorted([first.returncode, second.returncode]) == [0, 1], (
        first.stdout + first.stderr + second.stdout + second.stderr)
    refused = first if first.returncode else second
    assert "fresh output directory" in refused.stderr
    assert (output / "tessera_serving_manifest.json").is_file()


def test_fixture_guard_rejects_checkpoint_tensors(tmp_path):
    result = _run("probe-fixture", tmp_path, tmp_path / "unused", tmp_path / "plan.json")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("collision", ["existing", "same"])
def test_cached_stock_twin_requires_a_distinct_fresh_output(
        tmp_path, monkeypatch, dense_only, dense_bundle_128, collision):
    _, _, run = dense_only
    monkeypatch.setattr(export_serving, "output_partitions", lambda census, module: [128])
    bundle, main = copytree(dense_bundle_128, tmp_path / "dense"), tmp_path / "packed"
    control = tmp_path / "control"
    run(control, "--dense-cache", bundle / "manifest.json", "--stock-twin", tmp_path / "control-twin")
    assert (control / "tessera_serving_manifest.json").is_file()
    assert (tmp_path / "control-twin" / "model.safetensors").is_file()

    if collision == "existing":
        twin = tmp_path / "zz-existing"
        twin.mkdir()
        original = {"model.safetensors": b"existing shard", "config.json": b"existing config",
                    "tessera_serving_manifest.json": b"existing serving manifest"}
        for name, data in original.items():
            (twin / name).write_bytes(data)
        reason = "fresh output directory"
    else:
        twin = main / ".." / main.name
        reason = "distinct output directories"
    with pytest.raises(SystemExit, match=reason):
        run(main, "--dense-cache", bundle / "manifest.json", "--stock-twin", twin)
    assert not main.exists()
    if collision == "existing":
        assert all((twin / name).read_bytes() == data for name, data in original.items())


def test_window_source_reaches_the_wire_the_dense_cache_and_the_part_identity(tmp_path, monkeypatch):
    """``--window-source`` binds every dense role it encodes (tessera#3178). Under
    ``auto_student_t5`` the sidecar holds both tables and each wire reads back; a dense
    cache serves only the source it was written under; parts of two sources do not merge."""
    from tessera.encode import DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD, row_excess_kurtosis
    from tessera.export import encode_linear
    from tessera.serving_parts import merge_serving_parts
    from tessera.shared_alphabet import checkpoint_tables, strip_shared_alphabet
    from tessera.unit_codec import read_unit_artifact

    rng = torch.Generator().manual_seed(3178)
    gaussian = torch.randn(128, 128, generator=rng)
    heavy = torch.randn(128, 128, generator=rng) / torch.randn(3, 128, 128, generator=rng).square().mean(0).sqrt()
    names = {0: "model.layers.0.feed_forward.w2.weight", 1: "model.layers.1.feed_forward.w2.weight"}
    src, tensors, run = _dense_source(tmp_path, monkeypatch, {names[0]: gaussian, names[1]: heavy})
    monkeypatch.setattr(export_serving, "output_partitions", lambda census, module: [128])
    kurtosis = [row_excess_kurtosis(tensors[name].float()) for name in names.values()]
    assert kurtosis[0] <= DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD < kurtosis[1]
    # The recipe, not the weight, fixes a table: name each by the encoder's own wire of a probe.
    probe = torch.randn(16, 32, generator=rng)
    sources = {strip_shared_alphabet(encode_linear(
        probe, grid=E4M3_GRID, q256=1024, scale_refit=0, name="probe.weight", window_source=source).blob)[1]: source
        for source in ("gaussian", "student_t5")}


    def written(folder):
        loaded = {}
        for shard in sorted(set(_read(folder / "model.safetensors.index.json")["weight_map"].values())):
            loaded.update(load_file(folder / shard))
        return loaded

    def same_tensors(folder, expected):
        actual = written(folder)
        return actual.keys() == expected.keys() and all(torch.equal(actual[key], expected[key]) for key in expected)

    def unit(folder, name):
        member, = parse_fused(written(folder)[name.removesuffix(".weight") + ".wire_bytes"].numpy().tobytes())
        return inline_unit(folder, member)

    whole = tmp_path / "auto"
    run(whole, "--window-source", "auto_student_t5")
    assert _read(whole / export_serving.WIRE_MANIFEST_NAME)["window_source"] == "auto_student_t5"
    wires = written(whole)
    kept = {layer: sources[strip_shared_alphabet(unit(whole, name))[1]] for layer, name in names.items()}
    # The screen holds the Gaussian rows to the Gaussian table; the heavy rows' objective kept Student-t.
    assert kept == {0: "gaussian", 1: "student_t5"}
    assert set(checkpoint_tables(whole)) == set(sources)
    # Refs #3178: only the Student-t unit names its source (minor 11), and the checkpoint
    # declares the highest minor an auto policy can write.
    from tessera.container import parse_head

    heads = {layer: parse_head(unit(whole, name)) for layer, name in names.items()}
    assert {layer: (head.schema_minor, getattr(head.manifest.reach, "window_source", None))
            for layer, head in heads.items()} == {0: (7, None), 1: (11, "student_t5")}
    assert _read(whole / "config.json")["quantization_config"]["schema_minor"] == 11
    assert all(tuple(read_unit_artifact(unit(whole, name)).shape) == (128, 128) for name in names.values())

    bundle = tmp_path / "dense"
    run(bundle, "--encode-dense-only", "--window-source", "auto_student_t5")
    run(tmp_path / "packed", "--dense-cache", bundle / "manifest.json", "--window-source", "auto_student_t5")
    assert same_tensors(tmp_path / "packed", wires)
    with pytest.raises(ValueError, match="recipe identity mismatch"):
        run(tmp_path / "refused", "--dense-cache", bundle / "manifest.json")

    # A producer's --cached-units bundle of the same wires, under the source that wrote them.
    units = tmp_path / "units"
    units.mkdir()
    records = {}
    for layer, name in names.items():
        identity = cached_unit.encoding_input_identity(tensors[name], name, E4M3_GRID, 1024,
                                                       window_source="auto_student_t5")
        (units / f"unit-{layer}.wire").write_bytes(unit(whole, name))
        records[identity["unit"]] = cached_unit.make_unit_record(
            (units / f"unit-{layer}.wire").read_bytes(), identity, filename=f"unit-{layer}.wire")
    (units / "manifest.json").write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA, units=records,
                                                         source=source_identity(src))))
    with monkeypatch.context() as patch:
        patch.setattr(export_serving, "encode_dense_role", lambda *a, **kw: pytest.fail("cache encoded a role"))
        run(tmp_path / "cached", "--cached-units", units / "manifest.json", "--window-source", "auto_student_t5")
        assert same_tensors(tmp_path / "cached", wires)
        with pytest.raises(ValueError, match="recipe identity mismatch"):
            run(tmp_path / "cached-refused", "--cached-units", units / "manifest.json")

    image = ("--partition-runtime-image", "test/image@sha256:" + "a" * 64)
    parts = {}
    for index, source in ((0, "gaussian"), (1, "gaussian"), (0, "auto_student_t5"), (1, "auto_student_t5")):
        parts[index, source] = tmp_path / f"part-{index}-{source}"
        run(parts[index, source], "--partition", f"{index}/2", *image, "--window-source", source)
    options = {key: _read(path / export_serving.WIRE_MANIFEST_NAME)["export_partition"]["identity"]["options"]
               for key, path in parts.items()}
    # Part 0 holds only the Gaussian layer and still declares 11, so the auto parts merge.
    assert {key: _read(path / "tessera_part_config.json")["quantization_config"]["schema_minor"]
            for key, path in parts.items()} == {(0, "gaussian"): 9, (1, "gaussian"): 9,
                                                (0, "auto_student_t5"): 11, (1, "auto_student_t5"): 11}
    assert "window_source" not in options[0, "gaussian"]
    assert options[1, "auto_student_t5"].pop("window_source") == "auto_student_t5"
    assert options[1, "auto_student_t5"] == options[1, "gaussian"] == options[0, "gaussian"]
    merge_serving_parts([parts[0, "gaussian"], parts[1, "gaussian"]], tmp_path / "merged", src)
    merge_serving_parts([parts[0, "auto_student_t5"], parts[1, "auto_student_t5"]], tmp_path / "merged-auto", src)
    assert _read(tmp_path / "merged-auto" / export_serving.WIRE_MANIFEST_NAME)["window_source"] == "auto_student_t5"
    assert [_read(tmp_path / merged / "config.json")["quantization_config"]["schema_minor"]
            for merged in ("merged", "merged-auto")] == [9, 11]
    assert checkpoint_tables(tmp_path / "merged-auto") == checkpoint_tables(whole)
    assert same_tensors(tmp_path / "merged-auto", wires)
    with pytest.raises(ValueError, match="serving partition identity mismatch"):
        merge_serving_parts([parts[0, "gaussian"], parts[1, "auto_student_t5"]], tmp_path / "mixed", src)

    # No metric and no refit: the objective is the decoded squared error. The heavy unit's
    # Student-t encode beats its Gaussian encode by more than float32 decode noise, so the
    # choice above is not a near tie that another executor could flip.
    source = tensors[names[1]].double()
    sse = {table: float((read_unit_artifact(unit(path, names[1])).double() - source).square().sum())
           for table, path in (("gaussian", parts[1, "gaussian"]), ("student_t5", whole))}
    assert sse["student_t5"] < sse["gaussian"] * (1 - torch.finfo(torch.float32).eps ** 0.5), sse


def test_the_declared_minor_is_the_highest_a_planned_unit_can_write():
    """Refs #3204: an E2M1x2 width is a minor-10 ``scale_grid``. An E4M3 width is MX and stays in 9."""
    from tessera.container import SCALE_GRID_SCHEMA_MINOR, SHARED_ALPHABET_SCHEMA_MINOR, WINDOW_SOURCE_SCHEMA_MINOR

    minor, pair = export_serving.planned_schema_minor, export_serving.grid_for("E2M1x2")
    assert (minor("gaussian", []) == minor("gaussian", [(pair, None), (E4M3_GRID, 128), (E4M3_GRID, None)])
            == SHARED_ALPHABET_SCHEMA_MINOR)
    assert minor("gaussian", [(E4M3_GRID, 128), (pair, 32)]) == SCALE_GRID_SCHEMA_MINOR
    assert minor("auto_student_t5", []) == minor("student_t5", [(pair, 32)]) == WINDOW_SOURCE_SCHEMA_MINOR


def test_a_gaussian_plan_with_a_minor10_unit_declares_10_in_every_part(tmp_path, monkeypatch):
    """Refs #3204: every part of a Gaussian export declared minor 9, so the merge refused the part
    that holds an E2M1x2 ``scale_group_k`` unit. The minor now comes from the complete plan, so
    the part that holds only a minor-9 unit declares 10 too, and the parts merge."""
    from tessera.container import SCALE_GRID_SCHEMA_MINOR, parse_head
    from tessera.serving_parts import merge_serving_parts

    rng = torch.Generator().manual_seed(3204)
    names = ["model.layers.0.feed_forward.w2.weight", "model.layers.1.feed_forward.w2.weight"]
    src, _, run = _dense_source(tmp_path, monkeypatch, {names[0]: torch.randn(128, 128, generator=rng),
                                                         names[1]: torch.randn(128, 256, generator=rng)})
    monkeypatch.setattr(export_serving, "output_partitions", lambda census, module: [128])
    (tmp_path / "plan.json").write_text(json.dumps({names[0]: {"grid": "E4M3", "q256": 1024},
                                                    names[1]: {"grid": "E2M1x2", "q256": 896, "scale_group_k": 32}}))
    scales = tmp_path / "input_scales.safetensors"
    save_file({names[1].removesuffix(".weight") + ".input_global_scale": torch.ones(1)}, scales)
    parts = [tmp_path / f"part-{index}" for index in range(2)]
    for index, part in enumerate(parts):
        run(part, "--partition", f"{index}/2", "--partition-runtime-image", "test/image@sha256:" + "a" * 64,
            "--input-scales", scales)

    def minors(folder):
        index = _read(folder / "model.safetensors.index.json")["weight_map"]
        return {parse_head(member.blob).schema_minor for name, shard in index.items() if name.endswith(".wire_bytes")
                for member in parse_fused(load_file(folder / shard)[name].numpy().tobytes())}

    # The minor-10 unit is in part 1 alone.
    assert max(minors(parts[0])) < SCALE_GRID_SCHEMA_MINOR == max(minors(parts[1]))
    merge_serving_parts(parts, tmp_path / "merged", src)
    assert [_read(folder / config)["quantization_config"]["schema_minor"] for folder, config in (
        (parts[0], "tessera_part_config.json"), (parts[1], "tessera_part_config.json"),
        (tmp_path / "merged", "config.json"))] == [SCALE_GRID_SCHEMA_MINOR] * 3


def test_window_source_partition_options_and_cli(tmp_path, monkeypatch, capsys):
    from tessera.serving_parts import merge_serving_parts

    weights = {f"model.layers.{i}.feed_forward.w2.weight": torch.ones(128, 128) for i in range(2)}
    src, _, run = _dense_source(tmp_path, monkeypatch, weights)
    monkeypatch.setattr(export_serving, "output_partitions", lambda census, module: [128])
    key = "window_source_kurtosis_threshold"
    auto = "auto:gaussian,student_t:3,laplace"
    for source, t in (("student_t:2", None), ("auto:laplace,laplace", None),
                      ("auto:" + ",".join(f"student_t:{i}" for i in range(6, 15)), None),
                      ("gaussian", 0.5), ("student_t5", 1), (auto, "nan"), (auto, "inf"), (auto, "-inf")):
        with pytest.raises(SystemExit) as error:
            run(tmp_path / "bad", "--window-source", source,
                *([] if t is None else [f"--window-source-kurtosis-threshold={t}"]))
        assert error.value.code == 2
        assert ("window_source" if t is None else key) in capsys.readouterr().err

    def part(i, source, t=None):
        out = tmp_path / f"{i}-{source}-{t}"
        run(out, "--partition", f"{i}/2", "--partition-runtime-image", "test/image@sha256:" + "a" * 64,
            "--window-source", source, *([] if t is None else ["--window-source-kurtosis-threshold", t]))
        manifest = _read(out / export_serving.WIRE_MANIFEST_NAME)
        aliases = {"student_t:5": "student_t5", "auto:gaussian,student_t:3.0,laplace": auto}
        for fields in (manifest, manifest["export_partition"]["identity"]["options"]):
            assert fields["window_source"] == aliases.get(source, source)
            if t is None or t == 0.5:
                assert key not in fields
            else:
                assert json.dumps(fields[key]) == "0.0"
        return out

    part(0, "student_t:3")
    part(0, "laplace")
    merge_serving_parts([part(0, "student_t:5"), part(1, "student_t5")], tmp_path / "alias", src)
    left = part(0, auto)
    merge_serving_parts([left, part(1, "auto:gaussian,student_t:3.0,laplace", 0.5)], tmp_path / "same", src)
    with pytest.raises(ValueError, match="serving partition identity mismatch"):
        merge_serving_parts([left, part(1, auto, -0.0)], tmp_path / "mixed", src)


def test_window_source_auto_sidecar_and_dense_cache(tmp_path, monkeypatch):
    from tessera.export import encode_linear
    from tessera.shared_alphabet import checkpoint_tables, strip_shared_alphabet
    from tessera.unit_codec import read_unit_artifact

    # Give each candidate a weight reconstructed from its own concrete wire.
    sources = ("gaussian", "student_t:3", "laplace")
    probe = torch.randn(16, 128, generator=torch.Generator().manual_seed(3195))
    examples = [encode_linear(probe, name="probe.weight", grid=E4M3_GRID, q256=1024,
                              scale_refit=0, window_source=s).blob for s in sources]
    expected = {strip_shared_alphabet(blob)[1] for blob in examples}
    weights = {f"model.layers.{i}.feed_forward.w2.weight": read_unit_artifact(blob).repeat(8, 1)
               for i, blob in enumerate([*examples, examples[1]])}
    _, _, run = _dense_source(tmp_path, monkeypatch, weights)
    monkeypatch.setattr(export_serving, "output_partitions", lambda census, module: [128])
    policy = ("--window-source", "auto:" + ",".join(sources))
    options = (*policy, "--window-source-kurtosis-threshold", -2.5)
    out, bundle, packed = tmp_path / "auto", tmp_path / "bundle", tmp_path / "packed"
    run(out, *options)
    run(bundle, "--encode-dense-only", *options)
    run(packed, "--dense-cache", bundle / "manifest.json", *options)
    with pytest.raises(ValueError, match="recipe identity mismatch"):
        run(tmp_path / "wrong", "--dense-cache", bundle / "manifest.json", *policy)
    for folder in (out, packed):
        manifest = _read(folder / export_serving.WIRE_MANIFEST_NAME)
        assert manifest["window_source_kurtosis_threshold"] == -2.5
        assert set(checkpoint_tables(folder)) == expected
        wires = load_file(folder / "model.safetensors")
        used = {strip_shared_alphabet(inline_unit(folder, member))[1]
                for k, v in wires.items() if k.endswith(".wire_bytes")
                for member in parse_fused(v.numpy().tobytes())}
        assert used == expected


def test_window_source_threshold_leaves_cached_embedding_gaussian(tmp_path, monkeypatch):
    from tessera.export import encode_linear

    name = "model.embed_tokens.weight"
    w = torch.randn(128, 128, generator=torch.Generator().manual_seed(3195)).bfloat16()
    src, _, run = _dense_source(tmp_path, monkeypatch, {name: w})
    (src / "config.json").write_text(json.dumps(dict(architectures=["Qwen3ForCausalLM"], vocab_size=128,
                                                     hidden_size=128, tie_word_embeddings=False)))
    save_file({name: w, "lm_head.weight": w.flip(0)}, src / "model.safetensors")
    opts = dict(grid=E4M3_GRID, q256=1024)
    blob = encode_linear(w.float(), name=name, scale_refit=0, **opts).blob
    identity = cached_unit.encoding_input_identity(w, name, **opts)
    (tmp_path / "embed.wire").write_bytes(blob)
    record = cached_unit.make_unit_record(blob, identity, filename="embed.wire")
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA, source=source_identity(src),
                                     units={identity["unit"]: record})))
    out = tmp_path / "embedding"
    run(out, "--layers", "0", "--cached-units", cache, "--window-source", "auto:student_t:3,laplace",
        "--window-source-kurtosis-threshold", -2.5)
    member, = parse_fused(load_file(out / "model.safetensors")["model.embed_tokens.wire_bytes"].numpy().tobytes())
    assert inline_unit(out, member) == blob
