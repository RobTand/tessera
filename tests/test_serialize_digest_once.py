"""``container.serialize`` checks layout by default and hashes only on request.

The builder takes every digest over the bytes it hands ``serialize``, and every
reader (``parse``) hashes them again before it trusts them.  So a default
``serialize`` runs the accounting, layout and canonicality checks and hashes
nothing (tessera#3160).  ``verify_digests=True`` compares the manifest's, the
terminal's and every full plane's digest, and it hashes the region once, not
twice.  A reader still reaches ``verify_plane_region`` with no digest and
hashes for itself.
"""
import dataclasses
import hashlib

import pytest

from artifact_fixtures import make_artifact
from tessera import container
from tessera.container import parse, serialize, verify_plane_region
from tessera.errors import FootprintDisagreementError, SchemaError

_SHA256 = hashlib.sha256  # ``container.hashlib`` is this module: patch a copy


class _CountingSha256:
    def __init__(self):
        self.lengths = []
        self.inputs = []

    def __call__(self, data=b""):
        self.lengths.append(len(data))
        self.inputs.append(getattr(data, "obj", data))  # a plane is a view of its region
        return _SHA256(data)


@pytest.fixture
def artifact():
    return make_artifact()


def test_a_default_serialize_hashes_nothing(artifact, monkeypatch):
    manifest, region, blob = artifact
    counter = _CountingSha256()
    monkeypatch.setattr(container.hashlib, "sha256", counter)
    assert serialize(manifest, region) == blob
    assert not any(data is region for data in counter.inputs), counter.lengths


def test_serialize_verifying_digests_hashes_its_region_once(artifact, monkeypatch):
    manifest, region, blob = artifact
    counter = _CountingSha256()
    monkeypatch.setattr(container.hashlib, "sha256", counter)
    assert serialize(manifest, region, verify_digests=True) == blob
    assert counter.lengths.count(len(region)) == 1, counter.lengths


def test_serialize_still_compares_the_manifest_digest(artifact):
    manifest, region, _ = artifact
    forged = dataclasses.replace(manifest, payload_digest=bytes(32))
    with pytest.raises(SchemaError, match="payload_digest does not match the supplied plane region"):
        serialize(forged, region, verify_digests=True)


def test_serialize_still_compares_the_terminal_digest(artifact):
    manifest, region, _ = artifact
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    terminals = tuple(
        dataclasses.replace(t, payload_digest=bytes(32)) if t is full else t
        for t in manifest.terminals
    )
    forged = dataclasses.replace(manifest, terminals=terminals)
    with pytest.raises(SchemaError, match="do not match the declared payload digest"):
        serialize(forged, region, verify_digests=True)


def test_a_forged_plane_digest_is_refused_on_request_at_write_and_always_at_read(artifact):
    manifest, region, _ = artifact
    planes = tuple(dataclasses.replace(p, content_digest=bytes(32)) if p.kind.name == "ALPHABET"
                   else p for p in manifest.planes)
    forged = dataclasses.replace(manifest, planes=planes)
    with pytest.raises(SchemaError, match="ALPHABET: bytes do not match the plane's declared content digest"):
        serialize(forged, region, verify_digests=True)
    with pytest.raises(SchemaError, match="ALPHABET: bytes do not match the plane's declared content digest"):
        parse(serialize(forged, region))


def test_a_default_serialize_still_refuses_an_unaccounted_length(artifact):
    """Canonical padding is refused at write as well:
    ``test_review_1a.test_a_default_serialize_refuses_nonzero_alignment_padding``."""
    manifest, region, _ = artifact
    for wrong in (region[:-1], region + b"\0"):
        with pytest.raises(FootprintDisagreementError, match="physical bytes"):
            serialize(manifest, wrong)


def test_a_reader_still_hashes_the_region_itself(artifact, monkeypatch):
    manifest, region, _ = artifact
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    counter = _CountingSha256()
    monkeypatch.setattr(container.hashlib, "sha256", counter)
    assert verify_plane_region(manifest, full, region) == manifest.payload_digest
    assert counter.lengths.count(len(region)) == 1, counter.lengths
    flipped = bytearray(region)
    flipped[-1] ^= 1
    with pytest.raises(SchemaError, match="do not match the declared payload digest"):
        verify_plane_region(manifest, full, bytes(flipped))
