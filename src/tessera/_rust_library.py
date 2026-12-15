"""Shared manifest rules and private macOS mappings for the Rust libraries."""

import atexit
import ctypes
import json
import os
import platform
import re
import sys
import tempfile
from _ctypes import dlclose
from pathlib import Path

SCHEMA = "tessera.rust_engines.v1"
PIN = re.compile("[0-9a-f]{64}")


def _platform_os():
    return sys.platform


def _unique(pairs):
    doc = dict(pairs)
    if len(doc) != len(pairs):
        raise ValueError("duplicate manifest key")
    return doc


def manifest(data, arch, system):
    doc = json.loads(data, object_pairs_hook=_unique)
    if doc["schema"] != SCHEMA or (doc["arch"], doc["os"]) != (arch, system):
        raise ValueError(f"expected {SCHEMA} for {system}/{arch}")
    return doc["crates"]


def check_entry(entry, source, abi):
    if entry["source_sha256"] != source:
        raise ValueError("wrong source_sha256")
    if type(entry["abi_version"]) is not int or entry["abi_version"] != abi:
        raise ValueError("wrong abi_version")
    if not PIN.fullmatch(entry["sha256"]):
        raise ValueError("sha256 must have 64 lowercase hex digits")


def locate(module, crate, source, abi, read, error):
    """A bundle is complete. Only a checkout can use its own build or skip a stale one."""
    package = Path(module).resolve().parent
    bundle = package / "_rust_engines"
    bundled = os.path.lexists(bundle)
    path = (bundle if bundled else package.parent.parent / "rust/target") / "engines.json"
    if not bundled and (package.parent.name != "src" or not os.path.lexists(path)):
        return None
    try:
        entry = manifest(read(str(path)), platform.machine(), _platform_os())[crate]
        if not bundled and entry["source_sha256"] != source:
            return None
        check_entry(entry, source, abi)
        if not bundled:
            if not isinstance(entry["path"], str):
                raise ValueError("expected a library path")
            return entry["path"], entry["sha256"]
        name = entry["filename"]
        if not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
            raise ValueError(f"invalid bundled filename {name!r}")
        return str(bundle / name), entry["sha256"]
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise error(f"{path}: invalid {crate} manifest: {exc}") from exc


def load_dylib(data, path, check, close=dlclose):
    """Keep the verified copy until process exit. Discard failed loads immediately."""
    tmp = tempfile.TemporaryDirectory()
    try:
        copy = Path(tmp.name) / "engine.dylib"
        with open(copy, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
            out.write(data)
        if sys.platform == "darwin":
            lib = ctypes.CDLL(str(copy))
        else:
            raise OSError("a private dylib requires macOS")
        try:
            check(lib, path)
        except BaseException:
            close(lib._handle)
            raise
        atexit.register(tmp.cleanup)
        return lib
    except BaseException:
        tmp.cleanup()
        raise
