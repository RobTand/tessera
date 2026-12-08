"""Shared transitive-include staging & cache-key mutation check for RDNA register-direct lanes."""
from pathlib import Path
import re
import shutil
from types import SimpleNamespace

import pytest


def local_include_closure(csrc: Path, entry: str) -> set[str]:
    seen: set[str] = set()
    stack = [entry]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        text = (csrc / name).read_text()
        for inc in re.findall(r'^\s*#include\s+"([^"]+)"', text, flags=re.MULTILINE):
            if (csrc / inc).is_file():
                stack.append(inc)
    return seen


def assert_stages_and_hashes_transitive_includes(mod, monkeypatch, tmp_path) -> None:
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tessera import rdna_quant
    from tessera.serving import ext

    module_name = mod.__name__.rsplit(".", 1)[-1]
    csrc = Path(rdna_quant.__file__).resolve().parent / "serving" / "csrc"
    shadow_pkg = tmp_path / "shadow_pkg"
    shadow_csrc = shadow_pkg / "serving" / "csrc"
    def _copy_writable(src: str, dst: str) -> str:
        out = shutil.copy2(src, dst)
        Path(out).chmod(0o644)
        return out

    shutil.copytree(csrc, shadow_csrc, copy_function=_copy_writable)

    build = tmp_path / f"{module_name}{ext.GUARDED_BUILD_SUFFIX}"
    build.mkdir()
    pinned: list[str] = []
    monkeypatch.setattr(rdna_quant, "__file__", str(shadow_pkg / "rdna_quant.py"))
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *a, **k: str(build))
    monkeypatch.setattr(rdna_quant, "ensure_toolchain_on_path", lambda *_: None)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rdna_quant, "probed_platform_token", lambda *_: "gfx1151")
    monkeypatch.setattr(rdna_quant, "pin_build_arch", lambda arch, _: pinned.append(arch))
    monkeypatch.setattr(cpp_extension, "load", lambda **settings: settings)
    rdna_quant._load.cache_clear()
    try:
        call = mod._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))
        assert pinned == ["gfx1151"]
        assert call.get("keep_intermediates", True) is not False
        assert len(call["sources"]) == 1
        entry = Path(call["sources"][0]).name
        workspace = Path(call["build_directory"])
        assert workspace.parent == build.parent
        assert call["sources"] == [str(workspace / entry)]
        assert "--offload-arch=gfx1151" in call["extra_cuda_cflags"]
        expected = local_include_closure(shadow_csrc, entry)
        missing = {name for name in expected if not (workspace / name).is_file()}
        assert not missing, f"{module_name}: missing transitive headers: {missing}"
        for name in expected:
            assert (workspace / name).read_bytes() == (shadow_csrc / name).read_bytes()
        # Mutating any file in the transitive include closure must change the cache key.
        for name in sorted(expected):
            target = shadow_csrc / name
            orig = target.read_bytes()
            try:
                target.write_bytes(orig + b"\n// digest-probe\n")
                rdna_quant._load.cache_clear()
                mutated = mod._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))
                assert mutated["name"] != call["name"], f"{module_name}: {name} not hashed into extension name"
            finally:
                target.write_bytes(orig)
    finally:
        rdna_quant._load.cache_clear()
