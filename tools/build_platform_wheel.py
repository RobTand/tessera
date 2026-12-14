"""Bundle pinned Rust cdylibs in a Tessera manylinux or macOS wheel."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import struct
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_rust_engines import CRATES, _rust_library as rust  # noqa: E402

BUNDLE = "tessera/_rust_engines/"
MANIFEST = BUNDLE + "engines.json"
MACHINE = {"x86_64": 62, "aarch64": 183}
ALLOWED_NEEDED = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libutil.so.1",
                  "libresolv.so.2", "libgcc_s.so.1", "libstdc++.so.6", "ld-linux-x86-64.so.2", "ld-linux-aarch64.so.1"}


def _elf(data, arch):
    """Read DT_NEEDED via the load segments, including in a stripped ELF64 library."""
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", data, 16) != (3, MACHINE[arch]):
        raise ValueError(f"expected an ELF shared object for {arch}")
    start, = struct.unpack_from("<Q", data, 32)
    size, count = struct.unpack_from("<HH", data, 54)
    if size != 56 or start + size * count > len(data):
        raise ValueError("invalid ELF program headers")
    segments = [struct.unpack_from("<IIQQQQ", data, start + i * size) for i in range(count)]
    (offset, length), = ((o, n) for kind, _, o, _, _, n in segments if kind == 2)
    if not length or offset + length > len(data):
        raise ValueError("invalid ELF dynamic segment")
    tags = list(struct.iter_unpack("<qQ", data[offset:offset + length]))
    tags = tags[:[tag for tag, _ in tags].index(0)]
    address, = (v for tag, v in tags if tag == 5)
    length, = (v for tag, v in tags if tag == 10)
    offset, = (o + address - base for kind, _, o, base, _, n in segments
               if kind == 1 and base <= address < address + length <= base + n and o + n <= len(data))
    strings = data[offset:offset + length]
    names = {strings[v:strings.index(b"\0", v)].decode() for tag, v in tags if tag == 1}
    if names - ALLOWED_NEEDED:
        raise ValueError(f"ELF needs nonportable libraries {sorted(names - ALLOWED_NEEDED)}")


def _macho(data):
    """Check Mach-O load commands, including weak, lazy and re-exported dependencies."""
    magic, cpu, _, kind, count, length, _, _ = struct.unpack_from("<8I", data)
    if (magic, cpu, kind) != (0xfeedfacf, 0x100000c, 6) or 32 + length > len(data):
        raise ValueError("expected a Mach-O arm64 dylib")
    offset = 32
    for _ in range(count):
        cmd, size = struct.unpack_from("<II", data, offset)
        if size < 8 or size % 8 or offset + size > 32 + length:
            raise ValueError("invalid Mach-O load command")
        if cmd & 0x7fffffff in (0xc, 0x18, 0x1f, 0x20, 0x23):
            start, = struct.unpack_from("<I", data, offset + 8)
            if not 24 <= start < size:
                raise ValueError("invalid Mach-O library name")
            start += offset
            name = data[start:data.index(b"\0", start, offset + size)].decode()
            if not name.startswith(("/usr/lib/", "/System/Library/")) or ".." in name.split("/"):
                raise ValueError(f"Mach-O needs non-system library {name!r}")
        offset += size
    if offset != 32 + length:
        raise ValueError("invalid Mach-O command count")


def host_platform():
    if sys.platform == "darwin":
        major, minor = platform.mac_ver()[0].split(".")[:2]
        return f"macosx_{major}_{minor}_{platform.machine()}"
    major, minor = os.confstr("CS_GNU_LIBC_VERSION").split()[1].split(".")[:2]
    return f"manylinux_{major}_{minor}_{platform.machine()}"


def _entries(data, tag):
    match = re.fullmatch(r"(manylinux)_\d+_\d+_(x86_64|aarch64)|(macosx)_\d+_\d+_(arm64)", tag)
    if not match:
        raise ValueError(f"unsupported platform tag {tag!r}")
    arch = match[2] or match[4]
    system = "linux" if match[1] else "darwin"
    entries = rust.manifest(data, arch, system)
    if entries.keys() != CRATES.keys():
        raise ValueError(f"expected {sorted(CRATES)} in engines.json")
    for crate, module in CRATES.items():
        rust.check_entry(entries[crate], module.SOURCE_SHA256, module.ABI_VERSION)
    return system, arch, entries


def _library(crate, entry, data, arch):
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"{crate} sha256 mismatch")
    try:
        if arch == "arm64":
            _macho(data)
        else:
            _elf(data, arch)
    except struct.error as error:
        raise ValueError(f"malformed {crate} library") from error
    return "lib" + crate.replace("-", "_") + (".dylib" if arch == "arm64" else ".so")


def _record(files, record):
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    for name, data in files.items():
        if name != record:
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            writer.writerow((name, f"sha256={digest}", len(data)))
    writer.writerow((record, "", ""))
    return rows.getvalue().encode()


def _metadata(files, tag):
    wheel, = (name for name in files if name.endswith(".dist-info/WHEEL"))
    record = wheel.removesuffix("WHEEL") + "RECORD"
    lines = files[wheel].decode().splitlines()
    pure = "true" if tag == "any" else "false"
    if ([s for s in lines if s.startswith("Tag:")] != [f"Tag: py3-none-{tag}"]
            or [s for s in lines if s.startswith("Root-Is-Purelib:")] != [f"Root-Is-Purelib: {pure}"]):
        raise ValueError(f"WHEEL metadata does not match {tag}")
    return wheel, record


def check_platform(wheel, archive):
    files = {name: archive.read(name) for name in archive.namelist()}
    if len(files) != len(archive.namelist()):
        raise ValueError("duplicate wheel member")
    _, tag = wheel.name.removesuffix(".whl").split("-py3-none-")
    _, record = _metadata(files, tag)
    _, arch, entries = _entries(files[MANIFEST], tag)
    wanted = {MANIFEST}
    for crate, entry in entries.items():
        member = BUNDLE + entry["filename"]
        if "path" in entry or entry["filename"] != _library(crate, entry, files[member], arch):
            raise ValueError(f"wrong {crate} filename")
        wanted.add(member)
    if {name for name in files if name.startswith(BUNDLE)} != wanted:
        raise ValueError("unlisted library in wheel")
    if files[record] != _record(files, record):
        raise ValueError("wheel RECORD mismatch")


def add_engines(wheel, manifest, out_dir, platform_tag=None):
    tag = platform_tag or host_platform()
    system, arch, entries = _entries(manifest.read_bytes(), tag)
    with ZipFile(wheel) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        metadata, record = _metadata(files, "any")
        stamp = archive.getinfo(metadata).date_time
        if (not wheel.name.endswith("-py3-none-any.whl") or len(files) != len(archive.namelist())
                or any(name.startswith(BUNDLE) for name in files)):
            raise ValueError("expected a pure wheel without engines")
    files.pop(record)
    files[metadata] = files[metadata].replace(b"Root-Is-Purelib: true", b"Root-Is-Purelib: false").replace(
        b"Tag: py3-none-any", f"Tag: py3-none-{tag}".encode())
    for crate, entry in entries.items():
        data = Path(entry.pop("path")).read_bytes()
        entry["filename"] = _library(crate, entry, data, arch)
        files[BUNDLE + entry["filename"]] = data
    bundled = dict(schema=rust.SCHEMA, arch=arch, os=system, crates=entries)
    files[MANIFEST] = (json.dumps(bundled, indent=2, sort_keys=True) + "\n").encode()
    files = dict(sorted(files.items(), key=lambda pair: (".dist-info/" in pair[0], pair[0])))
    files[record] = _record(files, record)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / wheel.name.replace("-any.whl", f"-{tag}.whl")
    with ZipFile(dest, "w") as archive:
        for name, data in files.items():
            info = ZipInfo(name, stamp)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--platform")
    args = parser.parse_args()
    print(add_engines(args.wheel, args.manifest, args.out_dir, args.platform))
