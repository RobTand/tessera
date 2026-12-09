"""``tessera.native_wire.PINNED`` is a build of THIS crate source, and is published as such.

A pin records the SHA-256 of a library and of the crate source it was built
from (``SOURCE_SHA256``).  Recomputing the source digest here makes a crate edit
without a rebuild and a new pin fail, instead of serving the old engine under a
new commit.  The file list is explicit (no directory walk), and it is held to
the modules ``lib.rs`` declares, so a new module cannot escape the digest.
"""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

from tessera import native_wire

CRATE = Path(__file__).resolve().parents[1] / "rust" / "crates" / "tessera-wire-rs"
#: Every file the library is built from, in digest order (path expressions, so the
#: Bazel data inference sees each one).
SOURCES = (CRATE / "Cargo.toml", CRATE / "Cargo.lock", CRATE / "src" / "lib.rs", CRATE / "src" / "body.rs",
           CRATE / "src" / "engine.rs", CRATE / "src" / "ffi.rs", CRATE / "src" / "pool.rs",
           CRATE / "src" / "window.rs")


def crate_source_sha256() -> str:
    """SHA-256 over each source's path relative to the crate, and its bytes, in :data:`SOURCES` order."""
    digest = hashlib.sha256()
    for source in SOURCES:
        data = source.read_bytes()
        digest.update(f"{source.relative_to(CRATE).as_posix()}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def test_the_source_list_is_every_module_the_crate_declares():
    modules = re.findall(r"^pub mod (\w+);$", (CRATE / "src" / "lib.rs").read_text(), re.M)
    listed = {s.relative_to(CRATE).as_posix() for s in SOURCES}
    assert sorted(f"src/{m}.rs" for m in modules) == sorted(s for s in listed if s.startswith("src/")
                                                              and s != "src/lib.rs")


def test_the_pinned_libraries_were_built_from_this_source():
    assert crate_source_sha256() == native_wire.SOURCE_SHA256, (
        "rust/crates/tessera-wire-rs changed since the pinned libraries were built: rebuild them "
        "on every machine in PINNED, publish them, and update PINNED and SOURCE_SHA256 together")


def test_each_pin_names_a_normalized_library_path_and_a_digest():
    assert set(native_wire.PINNED) == {"x86_64", "aarch64"}
    for machine, (path, pin) in native_wire.PINNED.items():
        parts = path.split("/")[1:]
        assert path.startswith("/") and all(p not in ("", ".", "..") for p in parts), machine
        assert parts[-1] == "libtessera_wire_rs.so" and machine in parts, machine
        assert re.fullmatch(r"[0-9a-f]{64}", pin) and pin != "0" * 64, machine


#: macOS as ``native_wire`` meets it: ``os`` has no ``memfd_create`` and libc's dlsym fails.
_NO_MEMFD = r"""
import ctypes, os
os.__dict__.pop("memfd_create", None)
_cdll = ctypes.CDLL
class _Libc:
    def __init__(self, lib):
        self._lib = lib
    def __getattr__(self, name):
        if name == "memfd_create":
            raise AttributeError("dlsym(RTLD_DEFAULT, memfd_create): symbol not found")
        return getattr(self._lib, name)
ctypes.CDLL = lambda name, *a, **k: _Libc(_cdll(name, *a, **k)) if name is None else _cdll(name, *a, **k)
from tessera import native_wire
try:
    native_wire.load("/nonexistent/libtessera_wire_rs.so", "0" * 64)
except native_wire.WireEngineError as exc:
    assert "memfd_create" in str(exc), exc
else:
    raise SystemExit("load did not refuse")
"""


def test_a_platform_without_memfd_create_imports_and_refuses_a_load_by_name():
    """#2780: the import must not need ``memfd_create``; only a load does, and it says so."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.run([sys.executable, "-c", _NO_MEMFD], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
