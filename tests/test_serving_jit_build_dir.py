"""Every serving-lane JIT loader keys its build directory on the ABI (tessera#2590).

torch adds ``py{major}{minor}_cu{XY}`` to its own build directory only when
``TORCH_EXTENSIONS_DIR`` is unset. Flux sets it. Two installs with another
``torch.__version__`` or Python major.minor then shared one build directory per
serving library. Each loader below runs on CPU with ``cpp_extension.load``
replaced by a recorder, and its build-directory name must carry the torch
version and the Python major.minor. The contract module names do not change.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

from tessera import kernel_window_gemv, rdna_quant, rdna_window, regdirect_routed, routed_fused
from tessera import sm86_regdirect, two_term_fp8_cuda
from tessera.serving import backend, ext, mhc_fusion, nvfp4_quant


class _Recorded(Exception):
    """Raised by the stub ``load`` so the loader stops at its build directory."""


def _cleared(cached, *args):
    def drive():
        cached.cache_clear()
        try:
            cached(*args)
        finally:
            cached.cache_clear()
    return drive


def _routed_fused(module):
    return lambda: routed_fused.build_library(
        module, module, lambda src, build, token, verbose: cpp_extension.load(build_directory=build))


def _mhc_fused(explicit):
    def drive():
        directory = Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "explicit"
        directory.mkdir()
        mhc_fusion.MhcFusedLibrary(str(directory) if explicit else None)
    return drive


DRIVERS = {
    "window_gemv": _cleared(kernel_window_gemv._ext),
    "regdirect_routed": _cleared(regdirect_routed._ext),
    "routed_fused_e4m3": _routed_fused(ext.ROUTED_FUSED_E4M3_MODULE_NAME),
    "routed_fused_e2m1": _routed_fused(ext.ROUTED_FUSED_E2M1_MODULE_NAME),
    "two_term_fp8": _cleared(two_term_fp8_cuda._ext),
    "sm86_regdirect": _cleared(sm86_regdirect._library, "sm_121"),
    "rdna_window": _cleared(rdna_window._load, "gfx1201", 0),
    "rdna_quant": _cleared(rdna_quant._load, "gfx1201"),
    "nvfp4_quant": lambda: nvfp4_quant._load.__wrapped__("sm_121"),
    "mhc_fused": _mhc_fused(False),
    "mhc_fused_explicit_directory": _mhc_fused(True),
}

_PY = tuple(sys.version_info)
A = ("9.8.7+cuTEST", _PY)
B = ("9.9.9+cuOTHER", (_PY[0], _PY[1] + 1, *_PY[2:]))


def _fragments(torch_version, python):
    number, _, local = torch_version.partition("+")
    return number, local, f"py{python[0]}{python[1]}"


@pytest.fixture
def build_leaf(tmp_path, monkeypatch):
    """Drive one loader under a torch version and Python; return its build-directory name."""
    for name in (ext.LOAD_BUILT_ENV, backend.PLATFORM_TOKEN_ENV, "PYTORCH_ROCM_ARCH", "TESSERA_WINDOW_GEMV_PF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(backend, "backend", lambda torch=None: "cuda")   # sm_121 is a CUDA platform
    monkeypatch.setattr(backend, "platform_token", lambda device=0, torch=None: "sm_121")
    monkeypatch.setattr(backend, "probed_platform_token", lambda device=0, torch=None: "sm_121")
    monkeypatch.setattr(backend, "ensure_toolchain_on_path", lambda torch=None: None)
    monkeypatch.setattr(backend, "pin_build_arch", lambda token, torch=None: None)
    monkeypatch.setattr(kernel_window_gemv, "_ensure_toolchain_on_path", lambda: None)
    monkeypatch.setattr(sm86_regdirect, "ensure_toolchain_on_path", lambda torch=None: None)
    for module in (rdna_window, rdna_quant):
        monkeypatch.setattr(module, "ensure_toolchain_on_path", lambda torch=None: None)
        monkeypatch.setattr(module, "pin_build_arch", lambda token, torch=None: None)
    monkeypatch.setattr(ext, "_nvcc_for_build", lambda: "/nvcc")
    monkeypatch.setattr(ext, "toolchain_report", lambda torch: {"complete": True})
    monkeypatch.setattr(mhc_fusion.subprocess, "check_output", lambda *a, **k: "nvcc test version")
    seen = []

    def load(*args, **kwargs):
        seen.append(Path(kwargs["build_directory"]).name)
        raise _Recorded

    monkeypatch.setattr(cpp_extension, "load", load)
    runs = []

    def run(driver, torch_version, python):
        runs.append(tmp_path / f"ext{len(runs)}")   # one root per run: no marker or lease carries over
        runs[-1].mkdir()
        seen.clear()
        with monkeypatch.context() as m:
            m.setenv("TORCH_EXTENSIONS_DIR", str(runs[-1]))
            m.setattr(torch, "__version__", torch_version)
            m.setattr(sys, "version_info", python)
            with pytest.raises(_Recorded):
                driver()
        leaf, = seen
        return leaf

    return run


@pytest.mark.parametrize("name", DRIVERS)
def test_build_directory_carries_torch_version_and_python(build_leaf, name):
    leaves = {}
    for label, (torch_version, python) in (("a", A), ("b", B)):
        leaves[label] = build_leaf(DRIVERS[name], torch_version, python)
        assert leaves[label].endswith(ext.GUARDED_BUILD_SUFFIX), leaves[label]
        for fragment in _fragments(torch_version, python):
            assert fragment in leaves[label], f"{name}: {leaves[label]!r} omits {fragment!r}"
    for fragment in _fragments(*B):
        assert fragment not in leaves["a"], f"{name}: {leaves['a']!r} carries the other install's {fragment!r}"


@pytest.mark.parametrize("name", DRIVERS)
def test_a_rocm_torch_reaches_each_build_directory(build_leaf, monkeypatch, name):
    """The fixture's sm_121 platform is a CUDA one under each torch build (tessera#3029)."""
    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    assert build_leaf(DRIVERS[name], *A).endswith(ext.GUARDED_BUILD_SUFFIX)
