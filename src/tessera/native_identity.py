"""Bind a qualification module to its hashed, executable-mapped file inode."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _mountinfo_fields() -> list[list[str]]:
    """The single reader of Linux mount provenance for native files."""
    return [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
            if line.strip()]


def native_cache_mount(path) -> tuple[Path, Path, str]:
    """Resolve a cache's nearest existing parent to the mount the kernel
    serves it through.

    Missing, malformed or ambiguous provenance cannot identify a mount.
    """
    import re

    cache = Path(path).resolve()
    parent = cache
    while True:
        try:
            parent.stat()
            break
        except FileNotFoundError:
            if parent == parent.parent:
                raise RuntimeError(f"cache path {cache}: no existing parent for mount lookup")
            parent = parent.parent

    descriptor = os.open(parent, getattr(os, "O_PATH", os.O_RDONLY) | os.O_CLOEXEC)
    try:
        mount_id = _fd_mount_id(descriptor)
    finally:
        os.close(descriptor)
    entries = [fields for fields in _mountinfo_fields() if fields[0] == mount_id]
    if not entries:
        raise RuntimeError(f"cache path {cache}: mount provenance is not recorded")
    if len(entries) > 1:
        raise RuntimeError(f"cache path {cache}: mount provenance is ambiguous")
    try:
        separator = entries[0].index("-")
        if separator < 6 or len(entries[0]) < separator + 4:
            raise ValueError("incomplete mount fields")
        mountpoint = Path(re.sub(r"\\([0-7]{3})",
                                 lambda match: chr(int(match[1], 8)), entries[0][4]))
        if not mountpoint.is_absolute():
            raise ValueError("relative mount point")
        filesystem = entries[0][separator + 1]
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"cache path {cache}: mount provenance is malformed") from exc
    return cache, mountpoint, filesystem


def _fd_mount_id(fd: int) -> str:
    """The mount id the kernel serves this held descriptor through."""
    ids = [line.split(":", 1)[1].strip()
           for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
           if line.startswith("mnt_id:")]
    if len(ids) != 1:
        raise RuntimeError("native file mount identity is incomplete")
    return ids[0]


def mapped_file_device(fd: int) -> tuple[int, int]:
    """Kernel mapping device for this held FD, via its exact mount identity.

    Some filesystems report a per-subvolume st_dev while /proc/maps reports
    the backing superblock device. FD mount provenance bridges those views
    without dropping the mapped-device or inode check.
    """
    mount_id = _fd_mount_id(fd)
    mounts = [fields for fields in _mountinfo_fields() if fields[0] == mount_id]
    if len(mounts) != 1 or len(mounts[0]) < 3:
        raise RuntimeError("native file mount identity is not recorded")
    try:
        device = tuple(int(value) for value in mounts[0][2].split(":"))
    except ValueError as exc:
        raise RuntimeError("native file mount device is malformed") from exc
    if len(device) != 2:
        raise RuntimeError("native file mount device is malformed")
    return device


def executable_mappings_for_fd(fd: int, path: str | Path) -> tuple[list[str], str | None]:
    """Return matching executable mappings. Report fallback if any match uses it."""
    held = os.fstat(fd)
    path = str(path)
    matches = []
    rule = mount_device = None
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or fields[5] != path or "x" not in fields[1]:
            continue
        entry = "-".join(f"{int(value, 16):x}" for value in fields[0].split("-"))
        try:
            mapped = os.stat(f"/proc/self/map_files/{entry}")
        except PermissionError:
            mount_device = mount_device or mapped_file_device(fd)
            major, minor = (int(value, 16) for value in fields[3].split(":"))
            if (major, minor, int(fields[4])) != (*mount_device, held.st_ino):
                continue
            rule = "fd_mount_fallback"
        else:
            if (mapped.st_dev, mapped.st_ino) != (held.st_dev, held.st_ino):
                continue
            rule = rule or "map_files"
        matches.append(line)
    return matches, rule


def loaded_native_identity(lib, source, *, expected_sha256: str | None = None) -> dict:
    path = Path(lib.__file__).resolve()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise RuntimeError(f"loaded native bytes changed: {path}")
        matches, rule = executable_mappings_for_fd(handle.fileno(), path)
    if not matches:
        raise RuntimeError("returned native module is not mapped from the hashed file inode")
    source = Path(source)
    return dict(path=str(path), sha256=digest, pid=os.getpid(),
                source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                executable_mappings=matches, mapping_rule=rule)
