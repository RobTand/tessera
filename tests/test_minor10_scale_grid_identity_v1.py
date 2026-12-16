"""Gate A. Compare the wire with raw E2M1 and E8M0 bytes on CPU."""
from dataclasses import replace
import hashlib

import pytest
import torch
from safetensors.torch import save_file

from artifact_fixtures import make_artifact
from tessera import container, decode, encode, export, wire_recipes
from tessera.alphabet import E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.compact_prep import prepare_a4_wire_compact, prepare_window_lut_compact
from tessera.encoder_identity import encoder_fixture_id
from tessera.errors import GrammarError, ManifestError, SchemaError, TesseraError
from tessera.fused_frame import pack_fused
from tessera.manifest import BodyKind, Manifest, ScalePlane, ScalePlaneKind
from tessera.planes import PlaneLayout
from tessera.serving_parts import _part_tables
from tessera.shared_alphabet import (SIDECAR_NAME, checkpoint_sidecar, hydrate_shared_alphabet,
                                     strip_shared_alphabet)
from tessera.slicing import slice_unit
from tessera.unit_codec import parse_compact_wire, parse_unit_artifact, serialize_unit, window_table_bytes


PAIR = tuple_grid(E2M1_GRID, 2)


def _source():
    packed = torch.arange(256, dtype=torch.uint8).view(8, 32)
    packed[0, 1], packed[1, 1] = 0x8a, 0x8f
    scales = torch.tensor([*range(116, 128), 120, 121, 120, 121], dtype=torch.uint8).view(8, 2)
    return packed, scales


def test_legacy_bytes_and_encoder_identity():
    legacy = make_artifact(layout=PlaneLayout.LEGACY)[0]
    samples = [legacy.encode(i) for i in range(7)]
    weight = torch.arange(256).view(4, 64).float()
    inline, mx = [export.encode_linear(weight, grid=E4M3_GRID, q256=512, body=BodyKind.WINDOW,
                                       window_bits=8, scale_plane=plane, scale_refit=0).blob
                  for plane in (ScalePlaneKind.CHANNEL, ScalePlaneKind.MX)]
    samples.extend(container.parse(blob).manifest.encode() for blob in
                   (inline, mx, strip_shared_alphabet(inline)[0]))
    for minor, data in enumerate(samples):
        assert Manifest.decode(data, minor).encode(minor) == data
    v89 = export.encode_linear(weight, grid=PAIR, q256=896, **export._recipe_kwargs(export.served_recipe(PAIR, 896)))
    assert container.parse(v89.blob).manifest.geometry.half_weights == 16
    print("encoder_fixture_id", encoder_fixture_id().hex(), "k16_sha256", hashlib.sha256(v89.blob).hexdigest(),
          "legacy_manifest_sha256", hashlib.sha256(b"".join(samples)).hexdigest())
    assert container.SCHEMA_MINOR == 7
    assert container.SCHEMA_MINORS_READ == tuple(range(container.WINDOW_SOURCE_SCHEMA_MINOR + 1))


def test_all_identity_transitions_and_shaped_negative_control():
    table = encode.window_table(PAIR, 14, half=16)
    assert 0xaf not in table[:256]
    wire = export.repack_mxfp4(*_source())
    parsed = parse_unit_artifact(wire)
    table = parsed.unit.window_codes
    codes = torch.arange(256, dtype=torch.uint8).repeat(64)
    states = decode.replay_window(codes[None], 14, 8, torch.arange(64).repeat_interleave(256))
    assert torch.equal(states[0], torch.arange(16384))
    assert torch.equal(table[states[0]], codes)
    recipe = wire_recipes.identity_v1_recipe()
    assert (recipe["q256"], recipe["body_recipe"], recipe["scale_group_k"]) == (1024, "identity-v1", 32)
    assert recipe["scale_grid"] == "po2"
    assert recipe["table_sha256"] == hashlib.sha256(bytes(range(256)) * 64).hexdigest()


def test_all_packed_bytes_at_every_e8m0_word():
    packed = torch.arange(256, dtype=torch.uint8).view(16, 16)
    for word in range(256):
        scales = torch.full((16, 1), word, dtype=torch.uint8)
        if not -63 - 6 <= word - 127 <= 62 + 8:
            with pytest.raises((GrammarError, ManifestError), match="E8M0"):
                export.repack_mxfp4(packed, scales)
            continue
        blob = export.repack_mxfp4(packed, scales)
        got, words = export.unpack_mxfp4(blob)
        assert torch.equal(got, packed) and torch.equal(words, scales), word


def test_1214_slice_and_old_reader(monkeypatch):
    packed, scales = _source()
    blob = export.repack_mxfp4(packed.view(torch.int8), scales)
    assert blob == export.repack_mxfp4(packed, scales.view(torch.float8_e8m0fnu))
    for raw, words in ((packed[:7], scales[:7]), (packed, scales[:, :1]), (packed.float(), scales),
                       (packed, scales.float()), (packed[:, :-1], scales)):
        with pytest.raises(GrammarError):
            export.repack_mxfp4(raw, words)
    parsed = parse_unit_artifact(blob)
    m = parsed.manifest
    assert (m.schema_minor, m.body_recipe, m.scale_grid, m.max_span) == (10, "identity-v1", "po2", 11)
    assert m.folded_e4m3 and m.shared_alphabet_sha256 is None
    assert parsed.unit.body_bits[0, 2:4].tolist() == [0xaf, 0x88]
    pairs = decode.decode_codes_mixed(parsed.unit, parsed.grid, None)
    assert torch.equal(pairs, parsed.unit.body_bits)
    assert torch.equal(decode.unit_half_scales(parsed.unit), torch.exp2(scales.float().flatten() - 127))
    assert m.encode() == Manifest.decode(m.encode(), 10).encode()
    suffix = b"\0\x03po2\x0b\x0bidentity-v1"
    assert m.encode().endswith(suffix)
    for bad in (m.encode() + b"\0", m.encode()[:-1], m.encode()[:-len(suffix)] + b"\x02" + suffix[1:]):
        with pytest.raises(TesseraError):
            Manifest.decode(bad, 10)
    stripped, key, table = strip_shared_alphabet(blob)
    assert container.parse_head(stripped).schema_minor == 10
    assert hydrate_shared_alphabet(stripped, {key: table}, window_table_bytes) == blob
    assert torch.equal(export.unpack_mxfp4(stripped, shared_tables={key: table})[0], packed)
    monkeypatch.setattr(container, "SCHEMA_MINORS_READ", tuple(range(10)))
    for unit in (blob, stripped):
        with pytest.raises(SchemaError, match="1.10"):
            parse_unit_artifact(unit)


def test_part_table_presence_and_digest(tmp_path):
    blob = export.repack_mxfp4(*_source())
    shared, key, table = strip_shared_alphabet(blob)
    manifest = {"modules": {"w": {}}}
    path = tmp_path / "part.safetensors"

    def read(*members, minor=10):
        wire = pack_fused([(str(i), 8, data) for i, data in enumerate(members)])
        save_file({"w.wire_bytes": torch.frombuffer(bytearray(wire), dtype=torch.uint8)}, path)
        return _part_tables(0, tmp_path, manifest, {"schema_minor": minor}, {"w.wire_bytes": path.name})

    assert read(blob) == {}
    with pytest.raises(ValueError):
        read(shared)
    data, manifest["shared_alphabets"] = checkpoint_sidecar({key: table})
    sidecar = tmp_path / SIDECAR_NAME
    sidecar.write_bytes(data)
    assert read(blob, shared) == {key: table}
    with pytest.raises(ValueError):
        read(shared, minor=9)
    with pytest.raises(ValueError):
        read(blob)
    sidecar.write_bytes(data[:-1])
    with pytest.raises(ValueError):
        read(shared)


def test_a_part_declares_the_highest_minor_its_units_need(tmp_path):
    """https://github.com/RobTand/tessera/issues/3178: a minor-11 part carries minor-9, -10 and
    -11 units (a Qwen4 checkpoint holds all three); a lower part refuses a higher unit."""
    weights = torch.randn(32, 64, generator=torch.Generator().manual_seed(3178))
    common = dict(grid=E4M3_GRID, q256=1024, scale_refit=0)
    units = {9: strip_shared_alphabet(export.encode_linear(weights, **common).blob),
             10: strip_shared_alphabet(export.repack_mxfp4(*_source())),
             11: strip_shared_alphabet(export.encode_linear(weights, window_source="student_t5", **common).blob)}
    assert {minor: container.parse_head(unit[0]).schema_minor for minor, unit in units.items()} == {
        minor: minor for minor in units}
    manifest, path = {"modules": {"w": {}}}, tmp_path / "part.safetensors"
    tables = {key: table for _blob, key, table in units.values()}
    data, manifest["shared_alphabets"] = checkpoint_sidecar(tables)
    (tmp_path / SIDECAR_NAME).write_bytes(data)

    def read(minor, *members):
        wire = pack_fused([(str(i), 8, blob) for i, blob in enumerate(members)])
        save_file({"w.wire_bytes": torch.frombuffer(bytearray(wire), dtype=torch.uint8)}, path)
        return _part_tables(0, tmp_path, manifest, {"schema_minor": minor}, {"w.wire_bytes": path.name})

    assert read(11, *(blob for blob, _key, _table in units.values())) == tables
    for part, unit in ((9, 10), (9, 11), (10, 11)):
        with pytest.raises(ValueError, match=f"schema_minor {part} cannot carry a minor-{unit} unit"):
            read(part, units[unit][0])


def test_minor_11_names_the_source_of_a_scale_grid_table():
    """Refs #3178: a shaped E2M1x2 L14 table modelled on a Student-t source writes the minor-10
    fields and the source at minor 11, and reads back from its bytes alone."""
    pair = tuple_grid(E2M1_GRID, 2)
    served = wire_recipes.served_recipe(pair, 896)
    weights = torch.randn(16, 64, generator=torch.Generator().manual_seed(3178))
    unit = export.encode_linear(weights, grid=pair, q256=896, scale_refit=0, scale_grid="po2", body=served.body,
                                span=served.span, scale_plane=served.scale_plane, window_bits=served.window_bits,
                                window_seed=served.window_seed, window_sigma=2.0, window_source="student_t5")
    m = container.parse(unit.blob).manifest
    assert (unit.blob[10], m.scale_grid, m.body_recipe, m.reach.window_source) == (11, "po2", "shaped-l14", "student_t5")
    assert Manifest.decode(m.encode(), 11) == m
    stripped, key, table = strip_shared_alphabet(unit.blob)
    assert container.parse_head(stripped).schema_minor == 11
    assert hydrate_shared_alphabet(stripped, {key: table}, window_table_bytes) == unit.blob
    assert parse_unit_artifact(unit.blob).unit.window_source == "student_t5"


def test_span_refusal_padding_and_false_claims():
    packed = torch.zeros(16, 16, dtype=torch.uint8)
    scales = torch.arange(112, 128, dtype=torch.uint8)[:, None]
    with pytest.raises((GrammarError, ManifestError), match="span"):
        export.repack_mxfp4(packed, scales)
    scales[0] = scales[1]
    blob = export.repack_mxfp4(packed, scales)
    parsed = parse_unit_artifact(blob)
    m = parsed.manifest
    assert m.scale_plane.table == bytes(range(8, 121, 8))
    assert m.max_span == 14 and not m.folded_e4m3
    with pytest.raises(ManifestError, match="identity-v1"):
        replace(m, body_recipe="shaped-l14")
    with pytest.raises(ManifestError, match="max_span"):
        replace(m, max_span=15)
    with pytest.raises(ManifestError, match="po2"):
        replace(m, scale_plane=ScalePlane.lut(bytes([8, 9]), 1))
    with pytest.raises(ManifestError):
        replace(m, scale_plane=ScalePlane.lut(m.scale_plane.table, 1.5))
    with pytest.raises(TesseraError):
        parse_unit_artifact(container.serialize(replace(m, max_span=11), container.parse(blob).plane_region))
    cut = slice_unit(parsed, rows=(0, 2))
    shard, _, _ = serialize_unit(cut, "cut", PAIR, 2048, stamp=lambda: None)
    assert shard.max_span == 0 and shard.scale_plane.table == m.scale_plane.table
    cut = slice_unit(parsed, rows=(14, 16))
    _, _, padded = serialize_unit(cut, "cut", PAIR, 2048, stamp=lambda: None, alignment_bytes=64)
    assert container.parse(padded).manifest.max_span == 1
    parsed.unit.window_codes[0] = 1
    with pytest.raises(TesseraError, match="identity-v1"):
        serialize_unit(parsed.unit, "bad", PAIR, 2048, stamp=lambda: None)


@pytest.mark.parametrize("k", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("scale_grid", ["ue4m3", "po2"])
@pytest.mark.parametrize("refits", [0, 2, 4])
def test_shaped_refit_cut_and_kernel_slots(k, scale_grid, refits):
    weight = torch.randn(4, 256, generator=torch.Generator().manual_seed(3119))
    opts = dict(grid=PAIR, scale_group_k=k, scale_grid=scale_grid)
    scales, = export.prepare_initial_lut_scales([weight], **opts)
    scores, = export.prepare_column_importance_scores([weight])
    wire = export.encode_linear(weight, q256=256, scale_refit=refits, initial_lut_scales=scales,
                                column_importance=scores, **opts)
    blob, observed = wire.blob, wire.observed_wire
    assert isinstance(observed, container.ObservedWire)
    stripped, key, table = strip_shared_alphabet(blob, observed_wire=observed)
    assert hydrate_shared_alphabet(stripped, {key: table}, window_table_bytes) == blob
    parsed = parse_unit_artifact(blob)
    m = parsed.manifest
    assert (m.geometry.group_weights, m.geometry.half_weights) == (max(32, k), k)
    assert (m.schema_minor, m.scale_grid, m.body_recipe) == (10, scale_grid, "shaped-l14")
    with pytest.raises(GrammarError):
        export.unpack_mxfp4(blob)
    if scale_grid == "po2":
        with pytest.raises(GrammarError, match="encoder_profile_id"):
            parse_unit_artifact(container.serialize(replace(m, scale_grid="ue4m3"),
                                                    container.parse(blob).plane_region))
        assert not any(b % 8 for b in m.scale_plane.table)
    indices = parsed.unit.scale_refine.long().view(4, -1)
    exponents = parsed.unit.scale_lut[indices] >> 3
    assert m.max_span == int(exponents.max() - exponents.min())
    with pytest.raises(GrammarError):
        slice_unit(parsed, cols=(0, k // 2))
    assert slice_unit(parsed, cols=(0, k)).scale_refine.numel() == 4
    compact = prepare_window_lut_compact(parse_compact_wire(blob, device="cpu"), device="cpu")
    slots = (indices[::2] * 16 + indices[1::2]).T
    assert compact.half == k and torch.equal(compact.scale_plane, slots.flatten())


def test_legacy_a4_refuses_native_coarse_groups():
    wire = parse_compact_wire(export.repack_mxfp4(*_source()), device="cpu")
    with pytest.raises(GrammarError, match="sixteen-column scale groups"):
        prepare_a4_wire_compact(wire, device="cpu")


def test_refit_checks_the_new_span(monkeypatch):
    weight = torch.ones(4, 64)
    weight[:, :32] *= 2**14
    codes = torch.ones_like(weight)
    codes[:, :32] = 0.5
    calls = []

    def fixed_codes(*args, **kwargs):
        calls.append(True)
        return [(codes, None)]

    monkeypatch.setattr(encode, "_run_pass", fixed_codes)
    with pytest.raises(GrammarError, match="span"):
        encode.encode_unit(weight, PAIR, (2,) * 64, scale_grid="po2", half=32, scale_refit=2,
                           scale_plane=ScalePlaneKind.LUT, body=BodyKind.WINDOW, window_bits=14)
    assert len(calls) == 1


def test_shaped_initial_span_refusal():
    weight = torch.ones(4, 64)
    weight[:, :32] *= 2**15
    with pytest.raises(GrammarError, match="span"):
        export.encode_linear(weight, grid=PAIR, q256=256, scale_grid="po2", scale_group_k=32,
                             scale_plane=ScalePlaneKind.LUT, body=BodyKind.WINDOW, window_bits=14)


def test_raw_mx_and_invalid_grids_fail_closed():
    for options in ({}, {"scale_grid": "po2"}):
        with pytest.raises(GrammarError, match=r"ScalePlaneKind.MX.*E2M1"):
            encode.encode_unit(torch.ones(4, 64), PAIR, (2,) * 64, body=BodyKind.WINDOW,
                               window_bits=14, scale_plane=ScalePlaneKind.MX, **options)
    for k, grid in [(48, "po2"), (16, "other")]:
        with pytest.raises(GrammarError):
            export.encode_linear(torch.ones(4, 64), grid=PAIR, q256=256,
                                 scale_grid=grid, scale_group_k=k, scale_refit=0)


@pytest.mark.parametrize("k", [16, 32, 64])
@pytest.mark.parametrize("scale_grid", ["ue4m3", "po2"])
def test_reuse_initial_lut_across_rates_and_refits(k, scale_grid, monkeypatch):
    weights = list(torch.randn(2, 4, 64, generator=torch.Generator().manual_seed(3119)))
    opts = dict(grid=PAIR, scale_group_k=k, scale_grid=scale_grid)
    rungs = (384, 512, 640, 768, 896, 960)
    encoder_fixture_id()
    initial = "_po2_lut" if scale_grid == "po2" else "_pack_scales_lut_steps"
    fit = getattr(encode, initial)
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return fit(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(encode, initial, counted)
        scales = encode.prepare_initial_lut_scales(weights, **opts)
        cold = [export.encode_linear_planes(weights[0], q256=q, scale_refit=0,
                                            initial_lut_scales=scales[0], **opts) for q in rungs]
        assert len(calls) == len(weights)
    for q, (out, unit, _) in zip(rungs, cold):
        assert out.blob == export.encode_linear(weights[0], q256=q, scale_refit=0, **opts).blob
        unit.scale_refine.zero_()
        unit.scale_lut.zero_()
        for refits in range(5):
            settings = dict(opts, q256=q, scale_refit=refits)
            fresh = export.encode_linears(weights, **settings)
            cached = export.encode_linears(weights, initial_lut_scales=scales, **settings)
            assert [u.blob for u in cached] == [u.blob for u in fresh]
            single = export.encode_linear(weights[0], initial_lut_scales=scales[0], **settings)
            assert single.blob == fresh[0].blob


def test_initial_lut_binds_weight_and_transforms(monkeypatch):
    w = torch.randn(4, 64, generator=torch.Generator().manual_seed(3119))
    opts = dict(grid=PAIR, scale_grid="ue4m3", scale_group_k=16)
    scales, = encode.prepare_initial_lut_scales([w], **opts)

    def reuse(weight, **change):
        return export.encode_linear(weight, q256=384, initial_lut_scales=scales,
                                    scale_refit=0, **{**opts, **change})

    assert reuse(w).blob == export.encode_linear(w, q256=384, scale_refit=0, **opts).blob
    for change in (dict(grid=E4M3_GRID), dict(scale_group_k=32), dict(scale_grid="po2"),
                   dict(rotation=encode.RotationState.R_IN_ONLY), dict(with_diagonals=True),
                   dict(scale_plane=ScalePlaneKind.CHANNEL)):
        with pytest.raises(GrammarError):
            reuse(w, **change)
    for other in (w.clone(), w[:2], w.double(), w.to("meta")):
        with pytest.raises(GrammarError, match="initial_lut_scales"):
            reuse(other)
    with pytest.raises(GrammarError, match="initial_lut_scales"):
        encode.encode_unit(w, PAIR, (3,) * 64, scale_plane=ScalePlaneKind.LUT, scale_grid="ue4m3",
                           window_bits=14, body=BodyKind.WINDOW, initial_lut_scales=scales,
                           scale_headroom=0.5)
    with encode.lut_landing("grid"), pytest.raises(GrammarError, match="initial_lut_scales"):
        reuse(w)
    with monkeypatch.context() as patch:
        patch.setattr(encode, "_grid_peak", lambda grid: 7.)
        with pytest.raises(GrammarError, match="initial_lut_scales"):
            reuse(w)
    w.view(-1)[0].add_(1)
    with pytest.raises(GrammarError, match="initial_lut_scales"):
        reuse(w)
    with torch.inference_mode(), pytest.raises(GrammarError, match="initial_lut_scales"):
        encode.prepare_initial_lut_scales([w.clone()], **opts)
