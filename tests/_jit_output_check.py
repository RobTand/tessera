"""Exercise two JIT loaders with a shared cache and a real file mapping."""
import mmap
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from torch.utils import cpp_extension


def _load_path(loader, root, option):
    def link(name, sources, *, build_directory=None, is_python_module=True, **kwargs):
        directory = build_directory or cpp_extension._get_build_directory(name, verbose=False)
        path = Path(directory) / f"{name}.so"
        output = path.with_suffix(".link")
        output.write_bytes(str(os.getpid()).encode())
        output.replace(path)
        return SimpleNamespace(__file__=str(path)) if is_python_module else str(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("TESSERA_LOAD_BUILT", raising=False)
        patch.setenv("TORCH_EXTENSIONS_DIR", str(root / "cache"))
        patch.setattr(cpp_extension, "load", link)
        return Path(loader(patch, root, option))


def check_mapped_output(loader, root, option=None):
    first = _load_path(loader, root, option)
    with first.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        with multiprocessing.get_context("spawn").Pool(1) as worker:
            second = worker.apply_async(_load_path, (loader, root, option)).get(timeout=60)
        assert first.stat().st_ino == os.fstat(file.fileno()).st_ino, f"second link replaced {first.name}"
        assert mapped[:] == str(os.getpid()).encode()
        assert first != second and first.name == second.name
        return first, second
