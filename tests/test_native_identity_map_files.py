"""Check native mapping identity with synthetic Linux proc records."""

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.t8r_speed import declared_inputs, piece_major_protocol
from tessera import native_identity


@pytest.mark.parametrize("caller,error,message", [
    ("loaded", RuntimeError, "hashed file inode"),
    ("declared", ValueError, "held ELF inode"),
    ("piece_major", ValueError, "not executable-mapped"),
])
@pytest.mark.parametrize("entries,accepted,rule", [
    pytest.param([(30, 42, (200, 42), "r-xp", None)], [], None, id="btrfs-collision"),
    pytest.param([(30, 42, (100, 42), "r-xp", None)], [0], "map_files", id="exact"),
    pytest.param([(30, 42, (100, 43), "r-xp", None)], [], None, id="map-files-wrong-inode"),
    pytest.param([(30, 42, (100, 42), "r-xp", None), (30, 42, (200, 42), "r-xp", None)],
                 [0], "map_files", id="mixed"),
    pytest.param([(30, 42, PermissionError, "r-xp", None)], [0], "fd_mount_fallback",
                 id="permission-denied"),
    pytest.param([(31, 42, PermissionError, "r-xp", None)], [], None, id="fallback-wrong-device"),
    pytest.param([(30, 43, PermissionError, "r-xp", None)], [], None, id="fallback-wrong-inode"),
    pytest.param([(30, 42, (100, 42), "r-xp", None), (30, 42, PermissionError, "r-xp", None)],
                 [0, 1], "fd_mount_fallback", id="mixed-fallback"),
    pytest.param([(30, 42, (100, 42), "r--p", None)], [], None, id="nonexecuting"),
    pytest.param([(30, 42, (100, 42), "r-xp", "/foreign.so")], [], None, id="wrong-path"),
    pytest.param([(30, 42, FileNotFoundError, "r-xp", None)], None, None, id="missing-map-file"),
])
def test_executable_mapping_identity(tmp_path, monkeypatch, caller, error, message,
                                     entries, accepted, rule):
    raw = b"native library identity fixture"
    digest = hashlib.sha256(raw).hexdigest()
    path = tmp_path / "held library.so"
    path.write_bytes(raw)
    info = path.stat()
    held_stat = SimpleNamespace(st_dev=100, st_ino=42, st_size=info.st_size,
                                st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns)
    lines = []
    map_files = {}
    for index, (minor, inode, identity, perms, mapped_path) in enumerate(entries, start=1):
        start, end = index * 4096, (index + 1) * 4096
        maps_address = f"{start:08x}-{end:08x}"
        entry_address = f"{start:x}-{end:x}"
        lines.append(
            f"{maps_address} {perms} 00000000 00:{minor:02x} {inode} {mapped_path or path}")
        map_files[f"/proc/self/map_files/{entry_address}"] = identity

    def map_stat(file):
        key = str(file)
        if key not in map_files:
            raise FileNotFoundError(key)
        identity = map_files[key]
        if isinstance(identity, type) and issubclass(identity, OSError):
            raise identity(key)
        return SimpleNamespace(st_dev=identity[0], st_ino=identity[1])

    fake_os = SimpleNamespace(fstat=lambda fd: held_stat, stat=map_stat, getpid=os.getpid,
                              readlink=lambda file: str(path), pread=os.pread)
    for module in (native_identity, declared_inputs, piece_major_protocol):
        monkeypatch.setattr(module, "os", fake_os)

    with path.open("rb") as held:
        origin = f"/proc/self/fd/{held.fileno()}"
        proc_text = {
            "/proc/self/maps": "\n".join(lines),
            "/proc/self/fdinfo": "mnt_id:\t73\n",
            "/proc/self/mountinfo": "73 1 0:30 /held /stage rw - btrfs /dev/backing rw\n"
                                    "74 1 0:30 /foreign /other rw - btrfs /dev/backing rw\n",
        }
        proc_reads = []
        read_text, resolve = Path.read_text, Path.resolve

        def read_proc(file, *args, **kwargs):
            if str(file).startswith("/proc/"):
                proc_reads.append(str(file))
                if str(file.parent) == "/proc/self/fdinfo":
                    return proc_text[str(file.parent)]
                return proc_text[str(file)]
            return read_text(file, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_proc)
        monkeypatch.setattr(Path, "resolve", lambda file, *a, **kw:
                            path if str(file) == origin else resolve(file, *a, **kw))

        lib = SimpleNamespace(__file__=origin, __spec__=SimpleNamespace(origin=origin))

        def attest():
            if caller == "loaded":
                return native_identity.loaded_native_identity(lib, path, expected_sha256=digest)
            if caller == "piece_major":
                return piece_major_protocol.mapped_native_identity(lib, {
                    "origin_path": str(path), "path": str(path), "sha256": digest,
                    "files": {path.name: {"sha256": digest, "bytes": info.st_size,
                                          "mtime_ns": info.st_mtime_ns}},
                })
            owner = declared_inputs.NativeCallback.__new__(declared_inputs.NativeCallback)
            owner.fd, owner.module, owner.record = held.fileno(), lib, {}
            owner.entry = {"bytes": info.st_size}
            owner.file_id = (100, 42, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            lib.__name__ = owner.MODULE
            monkeypatch.setitem(sys.modules, owner.MODULE, lib)
            owner.attest_mapped(lib)
            assert owner.record["mapped_sha256"] == digest
            return owner.record

        if accepted is None:
            with pytest.raises(FileNotFoundError, match="/proc/self/map_files/"):
                attest()
        elif accepted:
            receipt = attest()
            assert receipt["executable_mappings"] == [lines[index] for index in accepted]
            assert receipt["mapping_rule"] == rule
        else:
            with pytest.raises(error, match=message):
                attest()
        if all(identity is not PermissionError for identity in map_files.values()):
            assert proc_reads == ["/proc/self/maps"]
