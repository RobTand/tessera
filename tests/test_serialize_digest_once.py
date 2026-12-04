"""``container.serialize`` hashes the plane region once, not twice.

It hashed the region against the manifest's digest and then again inside
``verify_plane_region`` against the terminal's.  Both comparisons stay, with
both messages; the second pass over the bytes goes.  A reader still reaches
``verify_plane_region`` with no digest and hashes for itself.
"""
import dataclasses
import hashlib

import pytest

from artifact_fixtures import make_artifact
from tessera import container
from tessera.container import serialize, verify_plane_region
from tessera.errors import SchemaError

_SHA256 = hashlib.sha256  # ``container.hashlib`` is this module: patch a copy


class _CountingSha256:
    def __init__(self):
        self.lengths = []

    def __call__(self, data=b""):
        self.lengths.append(len(data))
        return _SHA256(data)


@pytest.fixture
def artifact():
    return make_artifact()


def test_serialize_hashes_its_region_once(artifact, monkeypatch):
    manifest, region, blob = artifact
    counter = _CountingSha256()
    monkeypatch.setattr(container.hashlib, "sha256", counter)
    assert serialize(manifest, region) == blob
    assert counter.lengths.count(len(region)) == 1, counter.lengths


def test_serialize_still_compares_the_manifest_digest(artifact):
    manifest, region, _ = artifact
    forged = dataclasses.replace(manifest, payload_digest=bytes(32))
    with pytest.raises(SchemaError, match="payload_digest does not match the supplied plane region"):
        serialize(forged, region)


def test_serialize_still_compares_the_terminal_digest(artifact):
    manifest, region, _ = artifact
    full = max(manifest.terminals, key=lambda terminal: terminal.exact_bytes)
    terminals = tuple(
        dataclasses.replace(t, payload_digest=bytes(32)) if t is full else t
        for t in manifest.terminals
    )
    forged = dataclasses.replace(manifest, terminals=terminals)
    with pytest.raises(SchemaError, match="do not match the declared payload digest"):
        serialize(forged, region)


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
