"""Each producer CUDA extension keys its JIT build on every ABI input (tessera#2527).

``window_viterbi``, ``lut_fused`` and ``tcq_fused`` can share one
``TORCH_EXTENSIONS_DIR``. A library built under one ``torch.__version__`` or
Python major.minor must not load into a process with a different
``torch.__version__`` or Python major.minor. Thus the module name and the
build directory change when the ``.cu`` bytes, the compute capability,
``torch.__version__`` or the Python major.minor changes, and stay the same when
none of them changes. Each build also holds the process ``PATH`` lock, because
the loader can change ``PATH``.

The test drives each module's ``_cuda_ext_status`` on CPU. Stand-in ``nvcc`` and
``ninja`` files are on ``PATH``, torch reports a CUDA device, and
``cpp_extension.load`` records its call and compiles nothing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.utils.cpp_extension

from tessera import lut_fused, tcq_fused, window_viterbi


@pytest.fixture
def build(tmp_path, monkeypatch):
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("nvcc", "ninja"):
        (tools / tool).write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        (tools / tool).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tools), os.environ.get("PATH", "")]))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    calls = []

    def load(*, name, build_directory, **_):
        calls.append((name, build_directory, window_viterbi._CUDA_PATH_LOCK.locked()))
        return name

    monkeypatch.setattr(torch.utils.cpp_extension, "load", load)
    source = tmp_path / "kernel.cu"

    def run(module, *, cu, cap, torch_version, python):
        source.write_bytes(cu)
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(module, "_CUDA_EXT_CACHE", {})
            m.setattr(module, "_cuda_source_path", lambda: source)
            m.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
            m.setattr(torch, "__version__", torch_version)
            m.setattr(sys, "version_info", python)
            status = module._cuda_ext_status("cuda")
        assert status[0] == "loaded", status
        (name, directory, locked), = calls
        assert locked, f"{module.__name__} loads its extension outside _CUDA_PATH_LOCK"
        return name, Path(directory)

    return run


_PY = tuple(sys.version_info)
INPUTS = dict(cu=b"// v1\n", cap=(12, 1), torch_version=torch.__version__, python=_PY)
OTHER = dict(cu=b"// v2\n", cap=(12, 0), torch_version=f"{torch.__version__}-other",
             python=(_PY[0], _PY[1] + 1, *_PY[2:]))


@pytest.mark.parametrize("field", OTHER)
@pytest.mark.parametrize("module", [window_viterbi, lut_fused, tcq_fused], ids=lambda m: m.__name__)
def test_each_abi_input_keys_its_own_build(build, module, field):
    name, directory = build(module, **INPUTS)
    assert build(module, **INPUTS) == (name, directory), f"{module.__name__} rebuilds for the same inputs"
    other_name, other_directory = build(module, **{**INPUTS, field: OTHER[field]})
    assert other_name != name, f"{field} does not change the {module.__name__} module name"
    assert other_directory != directory, f"{field} does not change the {module.__name__} build directory"
