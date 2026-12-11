"""Each producer CUDA extension keys its JIT build on every ABI input (tessera#2527).

``window_viterbi``, ``lut_fused`` and ``tcq_fused`` can share one
``TORCH_EXTENSIONS_DIR``. A library built under one ``torch.__version__`` or
Python major.minor must not load into a process with a different
``torch.__version__`` or Python major.minor. Thus the module name and the
build directory change when the ``.cu`` bytes, the compute capability (on HIP,
``gcnArchName`` and ``hip_compat.cuh``), ``torch.__version__`` or the Python
major.minor changes, and stay the same when none of them changes. Each build also
holds the process ``PATH`` lock, because the loader can change ``PATH``.

The test drives each module's ``_cuda_ext_status`` on CPU. Stand-in ``nvcc`` (or
``hipcc``) and ``ninja`` files are on ``PATH``, torch reports a device, and
``cpp_extension.load`` records its call and compiles nothing.
"""
from __future__ import annotations

import os
import sys
import types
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


@pytest.mark.parametrize("module", [window_viterbi, lut_fused, tcq_fused], ids=lambda m: m.__name__)
def test_a_hip_build_targets_the_device_arch_without_contraction(tmp_path, monkeypatch, module):
    """On ROCm each producer extension builds for the device's bare ``gcnArchName``
    (tessera#481). It compiles copies of the source and ``hip_compat.cuh`` in the build
    directory, because torch writes the hipified twin next to the file it receives.
    It passes ``-ffp-contract=off``, because HIP's ``__fmul_rn`` is a plain multiply that
    hipcc contracts by default. It pins ``PYTORCH_ROCM_ARCH`` to the same arch only while
    it builds. The header keys the build. A wave64 device is refused by name and is not built.
    """
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("hipcc", "ninja"):
        (tools / tool).write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        (tools / tool).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tools), os.environ.get("PATH", "")]))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.2.53211", raising=False)
    warp = [32]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: types.SimpleNamespace(
        gcnArchName="gfx1201:sramecc-:xnack-", warp_size=warp[0]))
    src = tmp_path / "src"
    src.mkdir()
    source, compat = src / "kernel.cu", src / "hip_compat.cuh"
    source.write_bytes(b"// kernel\n")
    compat.write_bytes(b"// compat v1\n")
    monkeypatch.setattr(module, "_cuda_source_path", lambda: source)
    calls = []

    def load(**kwargs):
        calls.append({**kwargs, "arch_env": os.environ.get("PYTORCH_ROCM_ARCH")})
        return kwargs["name"]

    monkeypatch.setattr(torch.utils.cpp_extension, "load", load)

    def status():
        monkeypatch.setattr(module, "_CUDA_EXT_CACHE", {})
        return module._cuda_ext_status("cuda")

    assert status() == ("loaded", calls[-1]["name"])
    call, build = calls[-1], Path(calls[-1]["build_directory"])
    assert "_gfx1201_" in call["name"] and call["arch_env"] == "gfx1201"
    assert "PYTORCH_ROCM_ARCH" not in os.environ, "the arch pin outlived the build"
    assert [Path(s) for s in call["sources"]] == [build / "kernel.cu"]
    assert (build / "kernel.cu").read_bytes() == source.read_bytes()
    assert (build / "hip_compat.cuh").read_bytes() == compat.read_bytes()
    flags = call["extra_cuda_cflags"]
    assert "-ffp-contract=off" in flags and "-fmad=false" not in flags
    assert "--offload-arch=gfx1201" in flags and "-mno-wavefrontsize64" in flags
    assert [f for f in flags if f.startswith("-include")] == [f"-include{build / 'hip_compat.cuh'}"]

    compat.write_bytes(b"// compat v2\n")
    assert status()[0] == "loaded" and calls[-1]["name"] != call["name"], "hip_compat.cuh does not key the build"

    warp[0] = 64
    count = len(calls)
    refused = status()
    assert refused[0] == "no_toolchain" and "wave32" in refused[1] and len(calls) == count


@pytest.mark.parametrize("module", [window_viterbi, lut_fused, tcq_fused], ids=lambda m: m.__name__)
def test_the_hip_header_ships_beside_each_producer_source(module):
    """A HIP build reads ``hip_compat.cuh`` from beside the ``.cu`` it compiles, so the header is
    data of ``window_viterbi``.  Bazel runfiles hold only declared data, so this fails there when
    the BUILD target leaves the header out (tessera#481)."""
    assert module._cuda_source_path().with_name(Path(window_viterbi._HIP_COMPAT).name).is_file()
