"""Schema minor 9: a WINDOW unit whose table is kept once per checkpoint (tessera#2934).

Torch-free: the units are container artifacts built from fixed bytes
(``artifact_fixtures``) with a WINDOW body, so every check here is a check of
the container and the manifest, not of a decode.  The decode, the rank spans
and the export are in ``test_tp_byte_slices``, ``test_audit_byte_baseline``
and ``test_export_moe_write``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import struct

import pytest

from artifact_fixtures import ALPHABET_BLOB, make_artifact
from tessera.container import (SCALE_GRID_SCHEMA_MINOR, SCHEMA_MINOR, SCHEMA_MINORS_READ, SHARED_ALPHABET_SCHEMA_MINOR,
                               parse, serialize)
from tessera.errors import CanonicalEncodingError, ManifestError, SchemaError
from tessera.manifest import BodyKind, Manifest
from tessera.planes import PlaneKind, PlaneLayout
from tessera.shared_alphabet import (SIDECAR_NAME, checkpoint_tables, hydrate_shared_alphabet,
                                     read_shared_tables, strip_shared_alphabet, verify_table,
                                     write_shared_tables)


def _window(layout=PlaneLayout.LADDER) -> bytes:
    """A three-terminal WINDOW artifact whose ALPHABET plane is ``ALPHABET_BLOB``."""
    manifest, region, _ = make_artifact(layout=layout)
    return serialize(dataclasses.replace(manifest, body=BodyKind.WINDOW, window_bits=4), region)


def _one_byte_codes(manifest: Manifest) -> int:
    """The fixture's table length: ``ALPHABET_BLOB`` is ``2^L`` one-byte codes.  Its profile
    id names no grid, so ``unit_codec.window_table_bytes`` cannot resolve it."""
    return 1 << manifest.window_bits


def _manifest_bytes(blob: bytes) -> int:
    return struct.unpack_from("<I", blob, 16)[0]


def test_strip_then_hydrate_is_the_identity_and_moves_exactly_the_table():
    v1 = _window()
    v2, key, table = strip_shared_alphabet(v1)
    assert (v1[10], v2[10]) == (SCHEMA_MINOR, SHARED_ALPHABET_SCHEMA_MINOR)
    assert table == ALPHABET_BLOB and key == hashlib.sha256(table).hexdigest()
    assert hydrate_shared_alphabet(v2, {key: table}, _one_byte_codes) == v1
    # The region loses the table and nothing else; the manifest gains its digest.
    assert len(v1) - len(v2) == len(table) - (_manifest_bytes(v2) - _manifest_bytes(v1))
    one, two = parse(v1).manifest, parse(v2).manifest
    assert two.shared_alphabet_sha256.hex() == key and one.shared_alphabet_sha256 is None
    assert [t.exact_bytes for t in one.terminals] == [t.exact_bytes + len(table) for t in two.terminals]
    assert two.plane(PlaneKind.ALPHABET).element_count == 0
    from tessera.container import WINDOW_SOURCE_SCHEMA_MINOR

    assert SCHEMA_MINORS_READ == tuple(range(WINDOW_SOURCE_SCHEMA_MINOR + 1))


def _sourced(layout=PlaneLayout.LADDER, source="student_t5") -> bytes:
    """``_window`` whose reach record names a non-Gaussian table: a minor-11 unit."""
    from tessera.manifest import ReachParams

    manifest, region, _ = make_artifact(layout=layout)
    return serialize(dataclasses.replace(manifest, body=BodyKind.WINDOW, window_bits=4,
                                         reach=ReachParams(window_sigma=1.0, window_source=source)), region)


def test_minor_11_names_the_table_source_inline_and_shared():
    """https://github.com/RobTand/tessera/issues/3178: a non-Gaussian table's source rides the
    reach record at minor 11, inline and shared, and strip and hydrate stay exact inverses."""
    from tessera.container import SHARED_ALPHABET_SCHEMA_MINORS, WINDOW_SOURCE_SCHEMA_MINOR, parse_head

    assert WINDOW_SOURCE_SCHEMA_MINOR == 11
    assert SHARED_ALPHABET_SCHEMA_MINORS == (
        SHARED_ALPHABET_SCHEMA_MINOR, SCALE_GRID_SCHEMA_MINOR, WINDOW_SOURCE_SCHEMA_MINOR)
    v1 = _sourced()
    v2, key, table = strip_shared_alphabet(v1)
    for blob in (v1, v2):
        head = parse_head(blob)
        assert blob[10] == head.schema_minor == head.manifest.schema_minor == WINDOW_SOURCE_SCHEMA_MINOR
        assert head.manifest.reach.window_source == "student_t5"
    assert parse(v2).manifest.shared_alphabet_sha256.hex() == key
    assert hydrate_shared_alphabet(v2, {key: table}, _one_byte_codes) == v1
    assert len(v1) - len(v2) == len(table) - (_manifest_bytes(v2) - _manifest_bytes(v1))


def test_minor_11_refuses_what_it_cannot_mean():
    """Refs #3178: minor 11 is written only for a canonical non-Gaussian source, over a
    WINDOW body with a sigma in the LADDER layout; every lower minor refuses it, minor 12
    does not exist, and a minor-5 record still reads without a source."""
    from tessera.canonical import Writer
    from tessera.container import WINDOW_SOURCE_SCHEMA_MINOR
    from tessera.manifest import ReachParams

    manifest = parse(_sourced()).manifest
    raw = manifest.encode()
    assert Manifest.decode(raw, WINDOW_SOURCE_SCHEMA_MINOR) == manifest
    for minor in range(WINDOW_SOURCE_SCHEMA_MINOR):
        with pytest.raises(ManifestError):
            manifest.encode(minor)
    for call in (lambda: manifest.encode(12), lambda: Manifest.decode(raw, 12)):
        with pytest.raises(ManifestError, match="unsupported schema minor 12"):
            call()
    sigma_only = dataclasses.replace(manifest, reach=ReachParams(window_sigma=1.0))
    assert Manifest.decode(sigma_only.encode(), sigma_only.schema_minor).reach.window_source is None
    for plain in (sigma_only, parse(_window()).manifest):
        with pytest.raises(ManifestError, match="window_source"):
            plain.encode(WINDOW_SOURCE_SCHEMA_MINOR)
    tail = Writer().text("student_t5").bytes
    assert raw.endswith(tail)
    for text in ("gaussian", "student_t:5", "auto_student_t5"):
        with pytest.raises(ManifestError, match="window_source"):
            Manifest.decode(raw[:-len(tail)] + Writer().text(text).bytes, WINDOW_SOURCE_SCHEMA_MINOR)
    untagged = parse(_window()).manifest.encode() + Writer().bool(False).bool(False).bytes + tail
    with pytest.raises(ManifestError, match="reach"):
        Manifest.decode(untagged, WINDOW_SOURCE_SCHEMA_MINOR)
    for bad in (dict(reach=ReachParams(window_source="student_t5")), dict(body=BodyKind.TCQ, window_bits=0)):
        with pytest.raises(ManifestError, match="window_source"):
            dataclasses.replace(manifest, **bad)
    with pytest.raises(ManifestError, match="window_source.*LADDER"):
        _sourced(PlaneLayout.LEGACY)


def test_a_window_source_record_is_canonical_and_non_gaussian():
    """Refs #3178: ``ReachParams.window_source`` is one concrete non-Gaussian table in its
    canonical spelling, or absent; the minor-5 record bytes never carry it."""
    from tessera.canonical import Writer
    from tessera.manifest import ReachParams

    assert ReachParams(window_source="student_t:3").window_source == "student_t:3"
    for bad in ("gaussian", "student_t:5", "auto_student_t5", "auto:gaussian,laplace", "cauchy", 5, b"laplace"):
        with pytest.raises(ManifestError, match="window_source"):
            ReachParams(window_source=bad)
    plain, tagged = Writer(), Writer()
    ReachParams(window_seed=3).encode(plain)
    ReachParams(window_seed=3, window_source="laplace").encode(tagged)
    assert plain.bytes == tagged.bytes


def test_a_minor_9_blob_verifies_its_own_bytes_without_its_table():
    v2, _key, _table = strip_shared_alphabet(_window())
    assert parse(v2).manifest.shared_alphabet_sha256 is not None
    flipped = bytearray(v2)
    flipped[-1] ^= 1
    with pytest.raises(SchemaError):
        parse(bytes(flipped))


@pytest.mark.parametrize("case", ["none", "empty", "flip", "short", "other"])
def test_a_missing_or_corrupt_table_is_refused_by_its_digest(case):
    v2, key, table = strip_shared_alphabet(_window())
    tables = {"none": None, "empty": {}, "flip": {key: bytes([table[0] ^ 1]) + table[1:]},
              "short": {key: table[:-1]}, "other": {hashlib.sha256(b"x").hexdigest(): table}}[case]
    with pytest.raises(SchemaError, match="shared_alphabet_sha256"):
        hydrate_shared_alphabet(v2, tables, _one_byte_codes)


def test_only_a_self_contained_window_unit_is_stripped():
    _manifest, _region, tcq = make_artifact()
    with pytest.raises(SchemaError, match="TCQ"):
        strip_shared_alphabet(tcq)
    v2, _key, _table = strip_shared_alphabet(_window())
    with pytest.raises(SchemaError, match="already shared"):
        strip_shared_alphabet(v2)
    with pytest.raises(ManifestError, match="LADDER"):
        strip_shared_alphabet(_window(PlaneLayout.LEGACY))


def test_the_manifest_refuses_a_digest_it_cannot_mean():
    manifest = parse(strip_shared_alphabet(_window())[0]).manifest
    digest = manifest.shared_alphabet_sha256
    with pytest.raises(ManifestError, match="malformed shared_alphabet_sha256"):
        dataclasses.replace(manifest, shared_alphabet_sha256=digest[:31])
    with pytest.raises(ManifestError, match="WINDOW"):
        dataclasses.replace(manifest, body=BodyKind.TCQ, window_bits=0)
    inline = parse(_window()).manifest
    with pytest.raises(ManifestError, match="empty ALPHABET"):
        dataclasses.replace(inline, shared_alphabet_sha256=digest)
    with pytest.raises(ManifestError, match="carries a shared_alphabet_sha256"):
        inline.encode(SHARED_ALPHABET_SCHEMA_MINOR)
    with pytest.raises(ManifestError, match="needs minor 9"):
        manifest.encode(SHARED_ALPHABET_SCHEMA_MINOR - 1)


def test_a_header_minor_and_the_digest_must_agree():
    v1 = _window()
    v2, _key, _table = strip_shared_alphabet(v1)
    start, end = 24, 24 + _manifest_bytes(v2)
    with pytest.raises(CanonicalEncodingError, match="trailing"):
        Manifest.decode(v2[start:end], schema_minor=SHARED_ALPHABET_SCHEMA_MINOR - 1)
    with pytest.raises(CanonicalEncodingError):
        Manifest.decode(v1[24:24 + _manifest_bytes(v1)], schema_minor=SHARED_ALPHABET_SCHEMA_MINOR)


def test_verify_table_returns_the_bytes_it_checked():
    key = hashlib.sha256(ALPHABET_BLOB).digest()
    assert verify_table(key, {key.hex(): bytearray(ALPHABET_BLOB)}, len(ALPHABET_BLOB)) == ALPHABET_BLOB


def test_a_table_of_another_length_is_refused_before_it_is_checked_or_written():
    """Codex R1 P1-5 on #3086: a minor-9 unit that names the digest of a 1-byte table is
    refused with that table, by ``shared_alphabet_sha256`` and both lengths, and
    ``hydrate_shared_alphabet`` writes no artifact around it."""
    v2, _key, table = strip_shared_alphabet(_window())
    art = parse(v2)
    forged = hashlib.sha256(b"x").digest()
    crafted = serialize(dataclasses.replace(art.manifest, shared_alphabet_sha256=forged),
                        bytes(art.plane_region))
    message = f"shared_alphabet_sha256 {forged.hex()}: .* holds 1 bytes .* exactly {len(table)}"
    with pytest.raises(SchemaError, match=message):
        verify_table(forged, {forged.hex(): b"x"}, len(table))
    with pytest.raises(SchemaError, match=message):
        hydrate_shared_alphabet(crafted, {forged.hex(): b"x"}, _one_byte_codes)


def test_the_sidecar_round_trips_and_refuses_a_table_its_key_does_not_name(tmp_path):
    np = pytest.importorskip("numpy")
    load_file = pytest.importorskip("safetensors.numpy").load_file
    save_file = pytest.importorskip("safetensors.numpy").save_file
    tables = {hashlib.sha256(t).hexdigest(): t for t in (ALPHABET_BLOB, bytes(range(32)))}
    assert checkpoint_tables(tmp_path) == {}
    write_shared_tables(tmp_path / SIDECAR_NAME, tables)
    assert read_shared_tables(tmp_path / SIDECAR_NAME) == tables
    held = checkpoint_tables(tmp_path)
    assert held == tables and checkpoint_tables(tmp_path) is held
    with pytest.raises(TypeError):
        held["x"] = b""
    raw = load_file(str(tmp_path / SIDECAR_NAME))
    key = next(iter(raw))
    for name, bad in (("flip", {**raw, key: raw[key] ^ np.uint8(1)}),
                      ("name", {**{k: v for k, v in raw.items() if k != key}, "not-a-digest": raw[key]}),
                      ("rank", {**raw, key: raw[key].reshape(1, -1)})):
        path = tmp_path / f"{name}.safetensors"
        save_file(bad, str(path))
        with pytest.raises(SchemaError):
            read_shared_tables(path)
    with pytest.raises(SchemaError, match="shared_alphabet_sha256"):
        write_shared_tables(tmp_path / "bad.safetensors", {key: b"other bytes"})


@pytest.mark.parametrize("kind", ["symlink", "directory"])
def test_a_sidecar_that_is_not_a_regular_file_is_refused(tmp_path, kind):
    """Codex R1 P1-4 on #3086: the sidecar is opened without following a final symlink,
    and the open file must be a regular file, at load and wherever it is read."""
    folder = tmp_path / "model"
    folder.mkdir()
    if kind == "symlink":
        pytest.importorskip("safetensors.numpy", reason="the sidecar is a numpy-written safetensors file")
        write_shared_tables(tmp_path / "elsewhere.safetensors",
                            {hashlib.sha256(ALPHABET_BLOB).hexdigest(): ALPHABET_BLOB})
        (folder / SIDECAR_NAME).symlink_to(tmp_path / "elsewhere.safetensors")
    else:
        (folder / SIDECAR_NAME).mkdir()
    message = "is a symlink" if kind == "symlink" else "is not a regular file"
    with pytest.raises(SchemaError, match=message):
        checkpoint_tables(folder)
    with pytest.raises(SchemaError, match=message):
        read_shared_tables(folder / SIDECAR_NAME)


def test_strip_observation_binds_exact_bytes_and_keeps_plane_checks(monkeypatch):
    from tessera import container, shared_alphabet

    blob = _window()
    expected = strip_shared_alphabet(blob)
    obs = container.ObservedWire(blob)
    calls = []

    def count(data):
        calls.append(id(data))
        return parse(data)

    for module in (container, shared_alphabet):
        monkeypatch.setattr(module, "parse", count)
    for _ in range(2):
        assert strip_shared_alphabet(blob, observed_wire=obs) == expected
    assert calls == [id(blob)]
    with pytest.raises(ValueError, match="observed wire does not bind this bytes object"):
        strip_shared_alphabet(memoryview(blob).tobytes(), observed_wire=obs)
    with pytest.raises(SchemaError, match="already shared"):
        strip_shared_alphabet(expected[0], observed_wire=container.ObservedWire(expected[0]))
    legacy = _window(PlaneLayout.LEGACY)
    with pytest.raises(ManifestError, match="LADDER"):
        strip_shared_alphabet(legacy, observed_wire=container.ObservedWire(legacy))


def test_strip_hashes_the_stripped_region_once_and_never_copies_it(monkeypatch):
    """tessera#3157: one sha256 of the stripped region serves the manifest and its full
    terminal, the region is a view of the parsed artifact, and the blob is the same."""
    import types

    from tessera import shared_alphabet

    lengths, regions = [], []
    real_sha256, respell = hashlib.sha256, shared_alphabet._respell

    def counted(data=b""):
        lengths.append(memoryview(data).nbytes)
        return real_sha256(data)

    def observed(manifest, region, *args):
        regions.append(region)
        return respell(manifest, region, *args)

    v1 = _window()
    expected = strip_shared_alphabet(v1)
    monkeypatch.setattr(shared_alphabet, "hashlib", types.SimpleNamespace(sha256=counted))
    monkeypatch.setattr(shared_alphabet, "_respell", observed)
    v2, key, table = strip_shared_alphabet(v1)
    monkeypatch.undo()
    assert (v2, key, table) == expected
    region = len(parse(v2).plane_region)
    assert [type(view) for view in regions] == [memoryview]
    assert lengths.count(region) == 1, lengths
    assert hydrate_shared_alphabet(v2, {key: table}, _one_byte_codes) == v1
