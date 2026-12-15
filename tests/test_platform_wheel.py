"""Build the source release and check the two Rust engines in a platform wheel."""

import base64
import csv
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from tessera import native_wire
from tools import check_wheel

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = "tessera/_rust_engines/"
MANIFEST = BUNDLE + "engines.json"


def _elf(machine, needed):
    strings = b"\0" + needed.encode() + b"\0"
    table = 176 + 64
    size = table + len(strings)
    return (struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 3, machine, 1, 0, 64, 0, 0, 64, 56, 2, 0, 0, 0)
            + struct.pack("<IIQQQQQQ", 1, 5, 0, 4096, 4096, size, size, 4096)
            + struct.pack("<IIQQQQQQ", 2, 6, 176, 4272, 4272, 64, 64, 8)
            + struct.pack("<8Q", 1, 1, 5, 4096 + table, 10, len(strings), 0, 0) + strings)


def _macho(needed):
    path = needed.encode() + b"\0"
    path += bytes(-len(path) % 8)
    size = 24 + len(path)
    return (struct.pack("<8I", 0xfeedfacf, 0x100000c, 0, 6, 1, size, 0, 0)
            + struct.pack("<6I", 12, size, 24, 0, 0, 0) + path)


def test_macos_point_release_uses_the_installable_major_version_tag(monkeypatch):
    from tools import build_platform_wheel as wheel

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(wheel.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(wheel.platform, "mac_ver", lambda: ("14.6.1", ("", "", ""), "arm64"))
    assert wheel.host_platform() == "macosx_14_0_arm64"


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"):
        (root / name).symlink_to(ROOT / name)
    (root / "src").mkdir()
    (root / "src/tessera").symlink_to(ROOT / "src/tessera", target_is_directory=True)
    subprocess.run([sys.executable, "-m", "build", "--no-isolation"], cwd=root, check=True)
    name = "tessera_quant-" + check_wheel.declared()["version"]
    pure = root / "dist" / f"{name}-py3-none-any.whl"
    sdist = root / "dist" / f"{name}.tar.gz"
    return pure, sdist


def test_pure_wheel_and_sdist_need_an_external_wire_engine(release, tmp_path):
    pure, sdist = release
    assert check_wheel.main(["check_wheel", str(pure), str(sdist)]) == 0
    with ZipFile(pure) as archive:
        assert not any(name.startswith(BUNDLE) for name in archive.namelist())
        archive.extractall(tmp_path)
    subprocess.run([sys.executable, "-I", "-S", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from tessera import native_wire
native_wire.PINNED = {}
try:
    native_wire.engine()
except native_wire.WireEngineError as error:
    assert 'platform wheel' in str(error)
else:
    raise AssertionError('pure wheel accepted a missing wire engine')
""", str(tmp_path)], cwd=tmp_path, env={}, check=True)


def _build(tmp_path, pure, arch, system, tag, data):
    from tools import build_platform_wheel, build_rust_engines

    crates = {}
    for crate in build_rust_engines.CRATES:
        path = tmp_path / crate
        path.write_bytes(data)
        crates[crate] = build_rust_engines.entry(crate, path)
    manifest = tmp_path / "engines.json"
    manifest.write_text(json.dumps(dict(schema="tessera.rust_engines.v1", os=system, arch=arch, crates=crates)))
    return build_platform_wheel.add_engines(pure, manifest, tmp_path, tag)


@pytest.mark.parametrize("arch,system,tag,binary", [
    ("x86_64", "linux", "manylinux_2_39_x86_64", _elf(62, "libc.so.6")),
    ("aarch64", "linux", "manylinux_2_39_aarch64", _elf(183, "libm.so.6")),
    ("arm64", "darwin", "macosx_14_0_arm64", _macho("/usr/lib/libSystem.B.dylib")),
], ids=["linux-x86_64", "linux-aarch64", "macos-arm64"])
def test_platform_metadata_and_records(tmp_path, release, arch, system, tag, binary):
    wheel = _build(tmp_path, release[0], arch, system, tag, binary)
    assert wheel.name.endswith(f"-py3-none-{tag}.whl")
    with ZipFile(wheel) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    doc = json.loads(files[MANIFEST])
    assert (doc["arch"], doc["os"]) == (arch, system)
    assert set(doc["crates"]) == {"tessera-wire-rs", "tessera-alphabet-rs"}
    assert doc["crates"]["tessera-wire-rs"]["source_sha256"] == native_wire.SOURCE_SHA256
    for entry in doc["crates"].values():
        assert files[BUNDLE + entry["filename"]] == binary
        assert "path" not in entry and entry["sha256"] == hashlib.sha256(binary).hexdigest()
    meta = next(name for name in files if name.endswith(".dist-info/WHEEL"))
    assert "Root-Is-Purelib: false\n" in files[meta].decode()
    assert f"Tag: py3-none-{tag}\n" in files[meta].decode()
    record = meta.removesuffix("WHEEL") + "RECORD"
    rows = list(csv.reader(io.StringIO(files.pop(record).decode())))
    assert rows.pop() == [record, "", ""]
    assert sorted(rows) == sorted([name, "sha256=" + base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()).decode().rstrip("="), str(len(data))] for name, data in files.items())


@pytest.mark.parametrize("arch,system,tag,binary", [
    ("x86_64", "linux", "manylinux_2_39_x86_64", _elf(62, "libcrypto.so.3")),
    ("aarch64", "linux", "manylinux_2_39_aarch64", _elf(62, "libc.so.6")),
    ("arm64", "darwin", "macosx_14_0_arm64", _macho("@rpath/libcustom.dylib")),
    ("arm64", "darwin", "macosx_14_0_arm64", _macho("/usr/lib/../../opt/libcustom.dylib")),
], ids=["elf-dependency", "elf-machine", "mach-rpath", "mach-traversal"])
def test_reject_foreign_dependencies_or_machine(tmp_path, release, arch, system, tag, binary):
    with pytest.raises(ValueError, match="needs|machine|ELF"):
        _build(tmp_path, release[0], arch, system, tag, binary)


def test_built_engines_run_from_installed_wheel(tmp_path, release):
    from tools import build_platform_wheel, build_rust_engines

    try:
        paths = {"tessera-wire-rs": Path(os.environ["TESSERA_WIRE_RS_BUILT"]),
                 "tessera-alphabet-rs": Path(os.environ["TESSERA_ALPHABET_RS"])}
    except KeyError:
        if os.environ.get("TESSERA_RUST_ENGINES"):
            raise
        manifest = build_rust_engines.TARGET / "engines.json"
        if not manifest.is_file():
            pytest.skip("Build both Rust engines with tools/build_rust_engines.py")
    else:
        manifest = tmp_path / "engines.json"
        build_rust_engines.write_manifest(paths, manifest)
    wheel = build_platform_wheel.add_engines(release[0], manifest, tmp_path)
    assert check_wheel.main(["check_wheel", "--platform-wheel", str(wheel)]) == 0
    with ZipFile(wheel) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    entry = json.loads(files[MANIFEST])["crates"]["tessera-wire-rs"]
    for name in (MANIFEST, BUNDLE + entry["filename"], next(k for k in files if k.endswith("/RECORD"))):
        with ZipFile(wheel, "w") as archive:
            for key, data in files.items():
                archive.writestr(key, data + b"x" if key == name else data)
        assert check_wheel.main(["check_wheel", "--platform-wheel", str(wheel)]) == 1
