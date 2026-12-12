"""The model-level walk: a plan in, a checkpoint out, the same weights back."""
import json

import pytest
import torch

from tessera.alphabet import E2M1_GRID, tuple_grid
from tessera.errors import GrammarError
from tessera.export import (
    encode_linear,
    export_checkpoint,
    load_tessera_weight,
    read_checkpoint_config,
)

K2 = tuple_grid(E2M1_GRID, 2)


def _w(rows=64, cols=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=g).bfloat16()


@pytest.fixture(scope="module")
def single_w_export(tmp_path_factory):
    """One default export of ``w``; every consumer only reads it."""
    out = tmp_path_factory.mktemp("single")
    export_checkpoint({"w": _w()}, {"w": 896}, out, grid=K2)
    return out


@pytest.fixture(scope="module")
def sharded_export(tmp_path_factory):
    """Two source shards through the streaming exporter; every consumer only reads it."""
    from safetensors.torch import save_file

    from tessera.export import export_checkpoint_streaming

    base = tmp_path_factory.mktemp("sharded")
    src = base / "src"
    src.mkdir()
    tensors = {
        "layers.0.mlp.gate_proj.weight": _w(seed=1),
        "layers.1.mlp.gate_proj.weight": _w(seed=2),
    }
    weight_map = {}
    for i, (name, tensor) in enumerate(tensors.items(), start=1):
        shard = f"model-0000{i}-of-00002.safetensors"
        save_file({name: tensor}, str(src / shard), metadata={"format": "pt"})
        weight_map[name] = shard
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}))
    out = base / "out"
    report = export_checkpoint_streaming(
        src, out, {n: 896 for n in tensors}, grid=K2, device="cpu", copy_aux=False)
    return tensors, out, report


def test_checkpoint_round_trip_is_exact(tmp_path):
    tensors = {
        "layers.0.mlp.gate_proj.weight": _w(seed=1),
        "layers.0.mlp.up_proj.weight": _w(seed=2),
        "model.norm.weight": torch.ones(256).bfloat16(),
    }
    plan = {n: 896 for n in tensors if n.endswith("proj.weight")}
    report = export_checkpoint(tensors, plan, tmp_path, grid=K2)

    assert len(report.units) == 2
    assert report.quantized_params == 2 * 64 * 256
    for name in plan:
        got = load_tessera_weight(tmp_path, name)
        direct = encode_linear(tensors[name], grid=K2, q256=896, name=name)
        from tessera.unit_artifact import read_unit_artifact
        assert torch.equal(got, read_unit_artifact(direct.blob))


def test_the_index_total_size_is_the_bytes_on_disk(sharded_export):
    """``metadata.total_size`` is what a loader sizes a download by: the shard
    files as written, headers included.  ``report.total_bytes`` is the payload
    accountant's sum of wire regions, short by every safetensors header, and a
    checkpoint that prices itself under its own bytes is wrong in the one
    direction a loader cannot absorb (#138).
    """
    _tensors, out, report = sharded_export
    index = json.loads((out / "model.safetensors.index.json").read_text())
    on_disk = sum((out / shard).stat().st_size
                  for shard in set(index["weight_map"].values()))
    assert index["metadata"]["total_size"] == on_disk
    assert report.total_bytes < on_disk   # the accountant counts payload only


def test_passthrough_tensors_survive_verbatim(tmp_path):
    from safetensors import safe_open

    norm = torch.arange(8, dtype=torch.bfloat16)
    tensors = {"w": _w(), "model.norm.weight": norm}
    export_checkpoint(tensors, {"w": 896}, tmp_path, grid=K2)
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as h:
        assert torch.equal(h.get_tensor("model.norm.weight"), norm)
        # the quantized weight is NOT present under its own name, so a reader
        # that does not understand Tessera cannot load the blob as a weight
        assert "w" not in h.keys() and "w.tessera" in h.keys()


def test_config_declares_the_route_unbacked(single_w_export):
    """Principle 9: no runtime decodes this container, and a gate can read so."""
    config = read_checkpoint_config(single_w_export)
    assert config["route_status"] == "unbacked"
    assert config["grid"]["arity"] == 2


def test_config_records_the_trellis_weighting(single_w_export):
    """An encoder setting the merge guard compares, like ``scale.refit``."""
    from tessera.export import DEFAULT_TRELLIS_WEIGHTING

    config = read_checkpoint_config(single_w_export)
    assert DEFAULT_TRELLIS_WEIGHTING == "scale"
    assert config["trellis"]["weighting"] == "scale"
    assert config["trellis"]["span"] == 2


def test_body_bpp_excludes_passthrough_params(tmp_path):
    """principle 12: bpp is over quantizable params only."""
    tensors = {"w": _w(), "embed": torch.zeros(1000, 256).bfloat16()}
    report = export_checkpoint(tensors, {"w": 896}, tmp_path, grid=K2)
    assert report.quantized_params == 64 * 256
    assert report.passthrough_bytes == 1000 * 256 * 2
    assert float(report.body_bpp) < 8.0


def test_a_plan_that_names_a_missing_tensor_refuses(tmp_path):
    with pytest.raises(KeyError, match="not present"):
        export_checkpoint({"w": _w()}, {"nope": 896}, tmp_path, grid=K2)


def test_rows_indivisible_by_arity_refuse():
    with pytest.raises(GrammarError, match="arity"):
        encode_linear(_w(rows=63), grid=K2, q256=896, name="odd")


def test_r896_k2_declares_four_bits_per_parameter(tmp_path):
    """The arity factor is silent if wrong, so pin it to the number it means.

    ``R896`` is a PER-POSITION rate of 3.5 bits; the trellis spends 7 bits per
    code because a code spans two positions.  Passing the per-position number
    to the artifact builder yields a legal artifact declaring half its true
    rate.  On a unit large enough for the fixed forest planes to amortise, the
    body must land on 4.0 bpp -- 3.5 of payload plus the segment-2b scales.
    """
    report = export_checkpoint(
        {"w": _w(rows=512, cols=1024)}, {"w": 896}, tmp_path, grid=K2
    )
    assert 3.95 < float(report.body_bpp) < 4.10, float(report.body_bpp)


def test_config_declares_what_its_bytes_admit_at_load_and_derives_it(single_w_export):
    """The artifact says whether a rank can cut it, and the answer is derived.

    This field used to be ``tp_size: 1``, under a comment saying Tessera "must
    be *re-encoded* per rank, which makes an artifact TP-specific" and that the
    stamp existed "so a loader cannot quietly use it at the wrong degree".
    Both sentences were false: schema minor 4 (the shard record and the
    INITIAL_STATE plane) inverted the first the day after it was written, and
    no loader has ever read the field (tessera#328).

    What the exporter actually knows is whether the bytes it just wrote are
    sliceable at load, which is a property of the WIRE and not of any degree an
    operator passes -- so the config records the schema minor it wrote at and
    derives ``tp_agnostic`` from it through ``slicing.tp_agnostic_at_minor``,
    the one home of that rule.  The minor is read back off a blob this export
    wrote rather than compared to the constant, so a config that stopped
    describing its own bytes fails here.
    """
    from safetensors import safe_open

    from tessera.slicing import SLICEABLE_SCHEMA_MINOR, tp_agnostic_at_minor
    from tessera.unit_artifact import parse_unit_artifact

    config = read_checkpoint_config(single_w_export)
    with safe_open(str(single_w_export / "model.safetensors"), framework="pt") as h:
        blob = h.get_tensor("w" + config["blob_suffix"]).numpy().tobytes()
    written = parse_unit_artifact(blob).manifest.schema_minor
    assert config["schema_minor"] == written >= SLICEABLE_SCHEMA_MINOR
    assert config["tp_agnostic"] is tp_agnostic_at_minor(written) is True
    # The superseded stamp is gone, not renamed beside its replacement: a
    # second home for "which degree is this artifact for" is what drifted.
    assert "tp_size" not in config


def test_a_sharded_export_reads_back_through_its_index(sharded_export):
    """The streaming exporter writes one shard per input shard plus an index.

    A reader that assumes the single-file ``model.safetensors`` layout can read
    back nothing this format exports at scale -- which is every checkpoint the
    streaming path exists for.  This is the only test that exercises the
    multi-shard read, so without it the sharded artifact is write-only.
    """
    tensors, out, report = sharded_export
    plan = {n: 896 for n in tensors}
    assert len(report.units) == 2
    assert not (out / "model.safetensors").exists()  # sharded, not single-file

    from tessera.unit_artifact import read_unit_artifact

    for name in plan:
        direct = encode_linear(tensors[name], grid=K2, q256=896, name=name)
        assert torch.equal(
            load_tessera_weight(out, name), read_unit_artifact(direct.blob)
        )


def test_loading_an_absent_unit_names_the_index(single_w_export):
    with pytest.raises(KeyError):
        load_tessera_weight(single_w_export, "nope.weight")


def test_encode_settings_replay_a_config_at_its_own_meaning(single_w_export):
    """A config missing a setting means what the exporter meant THEN.

    The 151 GiB GLM export's config has no ``trellis`` key and a ``scale``
    block without ``refit``/``plane``: it was written at span 1, S6b, refit 0,
    unweighted.  Replaying it through today's defaults would silently rebuild
    a different artifact, so a missing key resolves to its legacy meaning.
    """
    from tessera.alphabet import grid_digest
    from tessera.export import (DEFAULT_TRELLIS_WEIGHTING, encode_settings_from_config,
                                grid_from_config)
    from tessera.manifest import ScalePlaneKind
    from tessera.trellis import ConvCode

    legacy = {"grid": {"digest": grid_digest(K2), "name": "E2M1x2", "base": "E2M1",
                       "partition": "coset", "arity": 2, "size": 256, "rate_cap": 7},
              "conv_memory": 6, "scale": {"group": 32, "half": 16},
              "rotation": "NONE", "with_diagonals": False}
    s = encode_settings_from_config(legacy)
    assert (s["span"], s["scale_plane"], s["scale_refit"], s["trellis_weighting"]) == \
        (1, ScalePlaneKind.S6B, 0, "none")
    assert s["code"] == ConvCode(memory=6)
    assert grid_from_config(legacy) == K2

    # today's exporter round-trips to today's defaults, generators included
    config = read_checkpoint_config(single_w_export)
    s = encode_settings_from_config(config)
    assert config["conv_generators"] == ["0o133", "0o171"]
    assert (s["span"], s["scale_plane"], s["scale_refit"], s["trellis_weighting"]) == \
        (2, ScalePlaneKind.LUT, 4, DEFAULT_TRELLIS_WEIGHTING)
    assert grid_from_config(config) == K2
    with pytest.raises(GrammarError, match="digest"):
        grid_from_config({**config, "grid": {**config["grid"], "arity": 1}})


@pytest.fixture
def export_source(tmp_path):
    from safetensors.torch import save_file

    src = tmp_path / "src"
    src.mkdir()
    for name in ("w", "w.tessera"):
        save_file({name: _w(rows=4)}, src / (name + ".safetensors"))
    return src


@pytest.mark.parametrize("alias", ["directory", "hardlink", "symlink"])
def test_stream_refuses_source_alias_before_writing(export_source, tmp_path, alias):
    from tessera.export import export_checkpoint_streaming

    src, out = export_source, tmp_path / "out"
    shard = src / "w.tessera.safetensors"
    original = shard.read_bytes()
    if alias == "directory":
        out.symlink_to(src, target_is_directory=True)
    else:
        out.mkdir()
        target = out / shard.name
        (target.hardlink_to if alias == "hardlink" else target.symlink_to)(shard)
    with pytest.raises(ValueError, match="source"):
        export_checkpoint_streaming(src, out, {}, grid=K2, device="cpu")
    assert shard.read_bytes() == original
    assert alias == "directory" or not (out / "w.safetensors").exists()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("seal", ["model.safetensors.index.json", "tessera_config.json"])
def test_export_preserves_previous_checkpoint(export_source, tmp_path, stream, seal):
    from tessera.export import export_checkpoint_streaming

    (tmp_path / seal).write_text("old")
    with pytest.raises(FileExistsError, match=seal):
        if stream:
            export_checkpoint_streaming(export_source, tmp_path, {}, grid=K2, device="cpu")
        else:
            export_checkpoint({"x": torch.ones(1)}, {}, tmp_path, grid=K2)
    assert (tmp_path / seal).read_text() == "old"


@pytest.mark.parametrize("stream", [False, True])
def test_export_refuses_global_key_collision(export_source, tmp_path, stream):
    from tessera.export import export_checkpoint_streaming

    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"w.*w\.tessera"):
        if stream:
            export_checkpoint_streaming(export_source, out, {"w": 896}, grid=K2, device="cpu",
                                        shard_filter={"w.safetensors"}, scale_refit=0)
        else:
            export_checkpoint({"w": _w(rows=4), "w.tessera": torch.ones(1)}, {"w": 896},
                              out, grid=K2, scale_refit=0)
    assert not out.exists()


@pytest.mark.parametrize("position", [1, 2])
def test_stream_detects_replaced_shard(export_source, tmp_path, position):
    from safetensors.torch import save_file
    from tessera.export import export_checkpoint_streaming

    out = tmp_path / "out"

    def replace_second(current, *_):
        if current == position:
            new = tmp_path / "new"
            save_file({"w.tessera": _w(rows=4, seed=9)}, new)
            new.replace(export_source / "w.tessera.safetensors")

    with pytest.raises(ValueError, match="w.tessera.safetensors"):
        export_checkpoint_streaming(export_source, out, {}, grid=K2, device="cpu", progress=replace_second)
    assert not (out / "tessera_config.json").exists()


def test_stream_reserves_config_and_seals_last(export_source, tmp_path):
    from tessera.export import export_checkpoint_streaming

    out = tmp_path / "out"
    (export_source / "tessera_config.json").write_text("{}")
    export_checkpoint_streaming(export_source, out, {}, grid=K2, device="cpu")
    assert read_checkpoint_config(out)["plan"] == {}
    failed = tmp_path / "failed"
    (failed / "aux.txt").mkdir(parents=True)
    (failed / "aux.txt" / "aux.txt").mkdir()
    (export_source / "aux.txt").write_text("aux")
    with pytest.raises(OSError):
        export_checkpoint_streaming(export_source, failed, {}, grid=K2, device="cpu")
    assert not (failed / "tessera_config.json").exists()


def test_stream_releases_report_blobs(sharded_export):
    _, _, report = sharded_export
    assert all(u.exact_bytes and not u.blob for u in report.units)
