"""A v1 cached-unit manifest may name each wire where it lies: no copy, link or unlink."""
import hashlib
import os

import pytest

from tessera.cached_unit import CACHE_SCHEMA, CachedUnitBundle, verify_cached_unit
from rooted_cached_bundle_support import rooted
from reuse_authority_fixture import AUTHORITY

SOURCE = {"sha256": "source"}


def record(key, path, blob=b""):
    return {"file": str(path), "blob_sha256": hashlib.sha256(blob).hexdigest(), "blob_bytes": len(blob),
            "identity": {"unit": key}}


def bundle(tmp_path, files, blobs=None):
    units = {key: record(key, path, (blobs or {}).get(key, b"")) for key, path in files.items()}
    directory = tmp_path / "bundle"
    directory.mkdir(exist_ok=True)
    return CachedUnitBundle({"schema": CACHE_SCHEMA, "source": SOURCE, "units": units},
                            directory, set(units), SOURCE)


def test_absolute_paths_read_the_producer_files_in_place(tmp_path):
    store = tmp_path / "producer"
    store.mkdir()
    wires = {key: store / f"{key}.tessera" for key in ("a", "b")}
    for key, path in wires.items():
        path.write_bytes(key.encode() * 3)
        os.chmod(path, 0o444)
    before = {key: path.stat() for key, path in wires.items()}
    cached = bundle(tmp_path, wires, {key: key.encode() * 3 for key in wires})
    for key, path in wires.items():
        blob, row = cached.read(key)
        after = path.stat()
        assert blob == key.encode() * 3 and row["file"] == str(path)
        assert (after.st_ino, after.st_nlink, after.st_ctime_ns) == (
            before[key].st_ino, 1, before[key].st_ctime_ns)


@pytest.mark.parametrize("spelling", ["{root}/x/../a.tessera", "/{root}/a.tessera", "{root}/./a.tessera",
                                      "{root}/a.tessera/", "producer/a.tessera", ""])
def test_unnormalized_spellings_refuse_at_construction(tmp_path, spelling):
    with pytest.raises(ValueError, match="local leaf or a normalized absolute path"):
        bundle(tmp_path, {"a": spelling.format(root=tmp_path)})


def test_two_spellings_of_one_file_are_one_file(tmp_path):
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "a.tessera").write_bytes(b"a")
    with pytest.raises(ValueError, match="duplicate cached unit filename"):
        bundle(tmp_path, {"a": "a.tessera", "b": tmp_path / "bundle" / "a.tessera"})


def test_rooted_bundles_keep_leaf_names(tmp_path):
    manifest, roots = rooted(tmp_path)
    manifest["units"]["expert"]["file"] = str(roots["added"] / "unit.tessera")
    with pytest.raises(ValueError, match="must be a local leaf: "):
        CachedUnitBundle(manifest, tmp_path, {"dense", "expert"}, manifest["source"], authority=AUTHORITY)


@pytest.mark.parametrize("kind", ["symlink", "symlinked_directory", "fifo", "directory"])
def test_reads_refuse_what_is_not_the_named_regular_file(tmp_path, kind):
    store = tmp_path / "producer"
    store.mkdir()
    (store / "real.tessera").write_bytes(b"wire")
    path = store / "a.tessera"
    if kind == "symlink":
        path.symlink_to(store / "real.tessera")
    elif kind == "symlinked_directory":
        (tmp_path / "alias").symlink_to(store)
        path = tmp_path / "alias" / "real.tessera"
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    cached = bundle(tmp_path, {"a": path})
    with pytest.raises(ValueError, match="escapes" if "symlink" in kind else "not a regular file"):
        cached.read("a")


def test_a_direct_record_still_binds_its_bytes(tmp_path):
    expected = {"unit": "a"}
    with pytest.raises(ValueError, match="blob size/sha256 mismatch"):
        verify_cached_unit(b"other", record("a", tmp_path / "a.tessera", b"wire"), expected)


def test_a_wire_whose_size_differs_from_its_record_refuses_before_it_is_read(tmp_path):
    path = tmp_path / "large.tessera"
    with path.open("wb") as wire:
        wire.truncate(64 << 20)
    with pytest.raises(ValueError, match="blob size/sha256 mismatch"):
        bundle(tmp_path, {"a": path}, {"a": b"wire"}).read("a")
