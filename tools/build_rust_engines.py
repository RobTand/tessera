"""Build Tessera's two locked cdylibs and record their inputs and output pins."""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tessera import _alphabet_rs, _rust_library, native_wire  # noqa: E402

TARGET = ROOT / "rust/target"
CRATES = {"tessera-wire-rs": native_wire, "tessera-alphabet-rs": _alphabet_rs}
WIRE = ROOT / "rust/crates/tessera-wire-rs"
ALPHABET = ROOT / "rust/crates/tessera-alphabet-rs"
SOURCES = {
    "tessera-wire-rs": (WIRE / "Cargo.toml", WIRE / "Cargo.lock", WIRE / "src/lib.rs", WIRE / "src/body.rs",
                        WIRE / "src/engine.rs", WIRE / "src/ffi.rs", WIRE / "src/pool.rs", WIRE / "src/window.rs"),
    "tessera-alphabet-rs": (ALPHABET / "Cargo.toml", ALPHABET / "Cargo.lock", ALPHABET / "src/lib.rs",
                            ALPHABET / "src/engine.rs"),
}


def crate_source_sha256(crate):
    digest = hashlib.sha256()
    for path in SOURCES[crate]:
        data = path.read_bytes()
        name = path.relative_to(ROOT / "rust/crates" / crate).as_posix()
        digest.update(f"{name}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def entry(crate, path):
    source = crate_source_sha256(crate)
    if source != CRATES[crate].SOURCE_SHA256:
        raise ValueError(f"{crate} source_sha256 changed to {source}. Update the loader pin first.")
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_sha256=source, abi_version=CRATES[crate].ABI_VERSION)


def write_manifest(paths, manifest):
    crates = {crate: entry(crate, paths[crate]) for crate in CRATES}
    doc = dict(schema=_rust_library.SCHEMA, arch=platform.machine(), os=sys.platform, crates=crates)
    manifest.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def cargo_build(crate):
    manifest = SOURCES[crate][0]
    output = subprocess.check_output(
        ["cargo", "build", "--release", "--locked", "--manifest-path", str(manifest),
         "--target-dir", str(TARGET), "--message-format=json"], text=True)
    library, = (Path(name) for msg in map(json.loads, output.splitlines())
                if msg["reason"] == "compiler-artifact" and msg["manifest_path"] == str(manifest)
                for name in msg["filenames"] if name.endswith((".so", ".dylib")))
    return library


if __name__ == "__main__":
    destination = TARGET / "engines.json"
    write_manifest({crate: cargo_build(crate) for crate in CRATES}, destination)
    print(destination)
