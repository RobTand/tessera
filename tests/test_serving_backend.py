"""The build's two dialects: which compiler, which platform, which key.

THE DEFECT THIS PINS (RobTand/tessera#452).  Both JIT loaders asked
``torch.cuda.get_device_capability()`` what to compile for and passed
``-gencode``/``-lineinfo``, which only ``nvcc`` accepts.  On a ROCm torch
``device.type`` is still ``"cuda"`` and the build path is still reached, so
nothing refused: ``hipcc`` rejected ``-gencode``, and -- worse than a build
failure -- ``get_device_capability()`` answered ``(12, 0)`` for gfx1201, the
SAME tuple NVIDIA's sm_120 answers with.  A build directory, a build identity
or a contract lookup keyed on that tuple is a key two platforms share.

The backend questions are answered against a stub ``torch`` whose
``version.hip``, ``get_device_properties`` and ``get_device_capability`` say
what a real ROCm or CUDA wheel would say -- so an AMD build decision is tested
on a box with no AMD device.  The HIP stubs' capability probe RAISES, so a
test passes only if the HIP path never asks for one.  The handful that drive a
loader end to end ``importorskip`` the real torch and say so.
"""
from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path
from pkgutil import resolve_name

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera.kernel_roster import WINDOW_GEMV_SOURCE  # noqa: E402
from tessera.serving import backend as backend_module  # noqa: E402
from tessera.serving import ext  # noqa: E402
from tessera.serving.ext import GUARDED_BUILD_SUFFIX  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "tessera"


# --------------------------------------------------------------------------
# stub devices
# --------------------------------------------------------------------------

class _NoCapability:
    """A ``get_device_capability`` that must never be reached on HIP."""

    def __call__(self, *args, **kwargs):
        raise AssertionError(
            "the HIP platform key was read from get_device_capability(); gfx1201 and "
            "sm_120 both answer (12, 0), so that tuple is a key two platforms share")


def _hip_torch(gcn_arch_name="gfx1201:sramecc+:xnack-", hip="7.2.53211"):
    torch = types.SimpleNamespace()
    torch.version = types.SimpleNamespace(hip=hip, cuda=None)
    properties = types.SimpleNamespace(gcnArchName=gcn_arch_name)
    torch.cuda = types.SimpleNamespace(
        get_device_properties=lambda device=0: properties,
        get_device_capability=_NoCapability(),
    )
    return torch


def _cuda_torch(capability=(12, 1)):
    torch = types.SimpleNamespace()
    torch.version = types.SimpleNamespace(hip=None, cuda="13.0")
    torch.cuda = types.SimpleNamespace(
        get_device_capability=lambda device=0: capability,
        get_device_properties=lambda device=0: types.SimpleNamespace(name="NVIDIA GB10"),
    )
    return torch


@pytest.fixture(autouse=True)
def _no_inherited_override(monkeypatch):
    monkeypatch.delenv(backend_module.PLATFORM_TOKEN_ENV, raising=False)


# --------------------------------------------------------------------------
# backend()
# --------------------------------------------------------------------------

def test_a_rocm_torch_is_the_hip_backend():
    assert backend_module.backend(_hip_torch()) == "hip"


def test_a_cuda_torch_is_the_cuda_backend():
    assert backend_module.backend(_cuda_torch()) == "cuda"


def test_the_backend_is_decided_by_torch_version_hip_and_nothing_else():
    """Not by ``device.type``, which is ``"cuda"`` on ROCm and must stay so.

    Every ``x.device.type != "cuda"`` refusal in the tree keeps meaning what
    it meant; the backend is a build question, asked of the wheel.
    """
    rocm = _hip_torch()
    rocm.cuda.is_available = lambda: True
    assert backend_module.backend(rocm) == "hip"
    rocm.version.hip = None
    assert backend_module.backend(rocm) == "cuda"


# --------------------------------------------------------------------------
# platform_token()
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("gfx1201:sramecc+:xnack-", "gfx1201"),
    ("gfx1201", "gfx1201"),
    ("gfx1151:xnack-", "gfx1151"),
    ("gfx1150:sramecc-:xnack+", "gfx1150"),
    ("gfx90a:sramecc+:xnack-  ", "gfx90a"),
])
def test_the_feature_suffixes_are_not_part_of_the_platform(name, expected):
    assert backend_module.gcn_arch_token(name) == expected


def test_the_hip_token_comes_from_gcn_arch_name():
    assert backend_module.platform_token(torch=_hip_torch()) == "gfx1201"


def test_the_cuda_token_comes_from_the_capability():
    assert backend_module.platform_token(torch=_cuda_torch((12, 1))) == "sm_121"
    assert backend_module.platform_token(torch=_cuda_torch((8, 9))) == "sm_89"


def test_the_twelve_zero_collision_is_never_used_as_a_key():
    """The whole reason this module exists.

    A gfx1201 device and an sm_120 device report the same
    ``get_device_capability()``.  The HIP stub's capability probe raises, so
    the only way this passes is if the HIP path never asks -- and the two
    tokens must differ, or a build directory, a build identity and a contract
    lookup are all shared between AMD and NVIDIA.
    """
    hip = backend_module.platform_token(torch=_hip_torch("gfx1201:xnack-"))
    nvidia = backend_module.platform_token(torch=_cuda_torch((12, 0)))
    assert hip == "gfx1201"
    assert nvidia == "sm_120"
    assert hip != nvidia
    with pytest.raises(AssertionError, match="key two platforms share"):
        _hip_torch().cuda.get_device_capability()


def test_a_capability_tuple_is_refused_as_a_token():
    for bad in [(12, 0), "12.0", "", "sm121", "gfx", None, "gfx1201:xnack-"]:
        with pytest.raises(backend_module.PlatformTokenError):
            backend_module.offload_flags(bad)


def test_a_rocm_torch_with_no_gcn_arch_name_refuses_rather_than_guesses():
    torch = _hip_torch()
    torch.cuda.get_device_properties = lambda device=0: types.SimpleNamespace()
    with pytest.raises(backend_module.PlatformTokenError, match="no honest source"):
        backend_module.platform_token(torch=torch)


# --------------------------------------------------------------------------
# offload_flags()
# --------------------------------------------------------------------------

def test_the_cuda_flags_are_the_gencode_pair_this_tree_has_always_passed():
    assert backend_module.offload_flags("sm_121") == [
        "-gencode", "arch=compute_121,code=sm_121"]
    assert backend_module.offload_flags("sm_121", joined=True) == [
        "-gencode=arch=compute_121,code=sm_121"]


def test_an_arch_specific_build_is_the_a_suffixed_pair_on_request_only():
    """The block-scaled FP4 MMA (``mma.sync ... kind::mxf4nvf4``) is an
    architecture-specific instruction: ptxas refuses it for ``compute_121``.
    A library that emits it asks for the ``a`` pair by name; every other
    build keeps the generic pair (the test above), byte for byte."""
    assert backend_module.offload_flags("sm_121", arch_specific=True) == [
        "-gencode", "arch=compute_121a,code=sm_121a"]
    assert backend_module.offload_flags("sm_121", arch_specific=True, joined=True) == [
        "-gencode=arch=compute_121a,code=sm_121a"]
    with pytest.raises(backend_module.PlatformTokenError, match="architecture-specific"):
        backend_module.offload_flags("gfx1151", arch_specific=True)


def test_the_hip_flags_are_one_explicit_offload_arch():
    """The explicit flag and torch's PYTORCH_ROCM_ARCH pin target one architecture."""
    assert backend_module.offload_flags("gfx1151") == ["--offload-arch=gfx1151"]
    assert backend_module.offload_flags("gfx1151", joined=True) == ["--offload-arch=gfx1151"]


def test_retained_hip_flags_must_name_the_device(tmp_path, monkeypatch):
    import hashlib
    from importlib import util
    from importlib.machinery import SourceFileLoader

    from tessera import native_identity
    from tessera.load_built import load_built

    records = tmp_path / "records"
    records.mkdir()
    built = tmp_path / "built"
    library = built / "hip_probe/hip_probe.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"value = 42")
    spec = util.spec_from_file_location
    monkeypatch.setattr(util, "spec_from_file_location",
                        lambda name, path: spec(name, path, loader=SourceFileLoader(name, str(path))))
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    monkeypatch.setattr(native_identity, "loaded_native_identity",
                        lambda lib, *args, **kw: {"path": lib.__file__})
    monkeypatch.setenv("TESSERA_LOAD_BUILT", str(built))
    monkeypatch.setenv("NATIVE_LIBRARY_RECORD_DIR", str(records))

    def load(device):
        return load_built("hip_probe", torch=_hip_torch(device),
                          platform_token=backend_module.platform_token,
                          probed_platform_token=backend_module.probed_platform_token,
                          retained_flags_match=backend_module.retained_flags_match)

    for token in ("gfx1151", "gfx1201"):
        row = dict(key="test", name="hip_probe", cflags=[f"--offload-arch={token}"],
                   library_so_sha256=digest, library_canonical_code_sha256=digest,
                   cubin_canonical_sha256s=[digest])
        (built / "build.json").write_text(json.dumps({"libraries": [row]}))
        assert load(token).value == 42
        for device in (token[:-1], "gfx9999"):
            with pytest.raises(RuntimeError, match="platform does not match"):
                load(device)
        bad_suffix = dict(row, cflags=[f"--offload-arch={token}:xnack-"])
        (built / "build.json").write_text(json.dumps({"libraries": [bad_suffix]}))
        with pytest.raises(RuntimeError, match="platform does not match"):
            load(token)

    bad_cflags = dict(key="test", name="hip_probe", cflags="--offload-arch=gfx1201",
                      library_so_sha256=digest, library_canonical_code_sha256=digest,
                      cubin_canonical_sha256s=[digest])
    (built / "build.json").write_text(json.dumps({"libraries": [bad_cflags]}))
    with pytest.raises(RuntimeError, match="incomplete cflags"):
        load("gfx1201")

    assert backend_module.retained_flags_match("sm_121", ["-gencode", "arch=compute_121,code=sm_121"])
    assert backend_module.retained_flags_match("sm_121", ["-gencode=arch=compute_121a,code=sm_121a"])
    assert not backend_module.retained_flags_match("sm_12", ["-gencode", "arch=compute_121,code=sm_121"])
    assert not backend_module.retained_flags_match("gfx120", ["--offload-arch=gfx1201"])
    assert not backend_module.retained_flags_match("gfx1201", ["--offload-arch", "gfx1201"])


def test_no_nvcc_only_flag_reaches_hipcc():
    """``-gencode``, ``-lineinfo`` and ``-Xptxas`` are nvcc's alone."""
    pytest.importorskip("torch")   # kernel_window_gemv imports it (tessera#309)
    from tessera.kernel_window_gemv import _window_gemv_cflags

    hip = _window_gemv_cflags("hip", "gfx1151", pf=1, verbose=True)
    assert not [flag for flag in hip
                if flag.startswith("-gencode") or flag in ("-lineinfo", "-Xptxas")]
    assert "--offload-arch=gfx1151" in hip


def test_cuda_window_gemv_preserves_arch_and_tuning_flags_and_uses_the_torch_standard():
    pytest.importorskip("torch")   # kernel_window_gemv imports it (tessera#309)
    from tessera.kernel_window_gemv import _window_gemv_cflags

    assert _window_gemv_cflags("cuda", "sm_121", pf=1, verbose=False) == [
        "-O3", "-lineinfo",
        "-DWINDOW_GEMV_PF=1",
        "-gencode", "arch=compute_121,code=sm_121",
    ]
    assert _window_gemv_cflags("cuda", "sm_121", pf=2, verbose=True) == [
        "-O3", "-lineinfo", "-Xptxas", "-v",
        "-DWINDOW_GEMV_PF=2",
        "-gencode", "arch=compute_121,code=sm_121",
    ]


def test_the_cuda_offload_flag_is_byte_for_byte_what_it_was():
    """The joined spelling the JIT lanes pass is the one-argument form."""
    from tessera.serving import backend

    assert backend.offload_flags("sm_121", joined=True) == [
        "-gencode=arch=compute_121,code=sm_121"]


# --------------------------------------------------------------------------
# the build-only override
# --------------------------------------------------------------------------

def test_the_override_decides_what_the_compiler_targets(monkeypatch):
    monkeypatch.setenv(backend_module.PLATFORM_TOKEN_ENV, "gfx1151")
    torch = _hip_torch("gfx1201:xnack-")
    assert backend_module.platform_token(torch=torch) == "gfx1151"
    assert backend_module.offload_flags(backend_module.platform_token(torch=torch)) == [
        "--offload-arch=gfx1151"]


def test_the_override_never_moves_the_probed_token(monkeypatch):
    """Telemetry reports the DEVICE.  The override is a build fact only."""
    monkeypatch.setenv(backend_module.PLATFORM_TOKEN_ENV, "gfx1151")
    torch = _hip_torch("gfx1201:xnack-")
    assert backend_module.probed_platform_token(torch=torch) == "gfx1201"
    assert backend_module.platform_token(torch=torch) == "gfx1151"


def test_a_nonsense_override_is_refused_before_it_reaches_a_compiler(monkeypatch):
    monkeypatch.setenv(backend_module.PLATFORM_TOKEN_ENV, "rm -rf /")
    with pytest.raises(backend_module.PlatformTokenError):
        backend_module.platform_token(torch=_hip_torch())


def test_the_override_gives_the_build_its_own_directory(monkeypatch, tmp_path):
    """A gfx1151 build and a gfx1201 build must never share a ninja workspace.

    The build directory is read off the loader rather than asserted: the
    loader is driven with a stub ``load`` that records what it was handed.
    """
    recorded = _drive_window_gemv_loader(monkeypatch, tmp_path,
                                         torch=_hip_torch("gfx1201:xnack-"),
                                         override="gfx1151")
    assert Path(recorded["build_directory"]).name == f"tessera_window_gemv_gfx1151_{ext.abi_tag()}_leased" + GUARDED_BUILD_SUFFIX
    assert "--offload-arch=gfx1151" in recorded["extra_cuda_cflags"]
    assert recorded["name"] == "tessera_window_gemv"


def test_torch_own_arch_flag_is_pinned_to_the_same_token(monkeypatch):
    """Measured on wsl-gpu: our explicit ``--offload-arch`` does not displace
    the one torch writes from ``PYTORCH_ROCM_ARCH``, so a stale variable put
    gfx1201 and gfx1151 on the same compile line.  One token, not two."""
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1201")
    backend_module.pin_build_arch("gfx1151", _hip_torch())
    assert os.environ["PYTORCH_ROCM_ARCH"] == "gfx1151"

    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1201")
    backend_module.pin_build_arch("sm_121", _cuda_torch())
    assert os.environ["PYTORCH_ROCM_ARCH"] == "gfx1201", (
        "the variable means nothing to nvcc; pinning it there would be a side effect "
        "with no reader")


def test_the_loader_pins_the_arch_variable_it_builds_under(monkeypatch, tmp_path):
    _drive_window_gemv_loader(monkeypatch, tmp_path, torch=_hip_torch("gfx1201:xnack-"))
    assert os.environ["PYTORCH_ROCM_ARCH"] == "gfx1201"


def test_the_probed_device_gives_the_build_its_own_directory(monkeypatch, tmp_path):
    recorded = _drive_window_gemv_loader(monkeypatch, tmp_path,
                                         torch=_hip_torch("gfx1201:xnack-"))
    assert Path(recorded["build_directory"]).name == f"tessera_window_gemv_gfx1201_{ext.abi_tag()}_leased" + GUARDED_BUILD_SUFFIX
    source, = recorded["sources"]
    assert Path(source).parent == Path(recorded["build_directory"]), (
        "a HIP build writes the hipified .hip beside the .cu; the loader must build a private copy")
    assert Path(source).read_bytes() == Path(WINDOW_GEMV_SOURCE).read_bytes()


def test_a_cuda_build_directory_carries_its_token_too(monkeypatch, tmp_path):
    recorded = _drive_window_gemv_loader(monkeypatch, tmp_path, torch=_cuda_torch((12, 1)))
    assert Path(recorded["build_directory"]).name == f"tessera_window_gemv_sm_121_{ext.abi_tag()}_leased" + GUARDED_BUILD_SUFFIX
    assert recorded["sources"] == [WINDOW_GEMV_SOURCE], (
        "nothing is generated on the CUDA path, so it builds the checkout's file")


def test_a_hip_build_writes_nothing_beside_a_read_only_source(monkeypatch, tmp_path):
    """#2544: a read-only checkout (``/work:ro``) failed 122 kernel tests, because
    hipify wrote ``window_gemv.hip`` beside the source it was handed."""
    pytest.importorskip("torch")
    import tessera.kernel_window_gemv as kg
    from tessera.serving import ext as serving_ext

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    source = checkout / "window_gemv.cu"
    source.write_bytes(Path(WINDOW_GEMV_SOURCE).read_bytes())
    monkeypatch.setattr(kg, "WINDOW_GEMV_SOURCE", str(source))
    monkeypatch.setattr(serving_ext, "native_source_path", lambda _: str(source))
    checkout.chmod(0o555)
    try:
        recorded = _drive_window_gemv_loader(monkeypatch, tmp_path, torch=_hip_torch("gfx1201:xnack-"),
                                             hipify=True)
    finally:
        checkout.chmod(0o755)
    assert not source.with_suffix(".hip").exists()
    assert Path(recorded["sources"][0]).with_suffix(".hip").is_file()


def test_a_library_built_for_an_absent_device_is_refused_by_name(monkeypatch, tmp_path):
    """The build happens -- that IS the gate -- and the load does not.

    The refusal names both tokens, because "wrong platform" without them is a
    complaint rather than a diagnosis.
    """
    with pytest.raises(backend_module.PlatformMismatchError) as caught:
        _drive_window_gemv_loader(monkeypatch, tmp_path,
                                  torch=_hip_torch("gfx1201:xnack-"),
                                  override="gfx1151", expect_refusal=True)
    message = str(caught.value)
    assert "gfx1151" in message and "gfx1201" in message
    assert "compile gate" in message or "compile-gate" in message


def _drive_window_gemv_loader(monkeypatch, tmp_path, *, torch, override=None,
                              expect_refusal=False, hipify=False):
    """Call ``kernel_window_gemv._ext`` with every outside edge stubbed.

    Only the flag/directory/refusal decisions are exercised: ``load`` records
    its keyword arguments and returns a sentinel, so no compiler runs.  With
    ``hipify``, it writes each ``.hip`` beside its source, as torch does on HIP.
    """
    pytest.importorskip("torch")   # kernel_window_gemv imports it (tessera#309)
    import tessera.kernel_window_gemv as kg
    from torch.utils import cpp_extension

    recorded: dict = {}

    def fake_load(**kwargs):
        recorded.update(kwargs)
        for source in kwargs["sources"] if hipify else ():
            Path(source).with_suffix(".hip").write_bytes(b"")
        (Path(kwargs["build_directory"]) / "tessera_window_gemv.so").write_bytes(b"")
        return "module"

    monkeypatch.setattr(cpp_extension, "load", fake_load)
    monkeypatch.setattr(kg, "torch", torch)
    monkeypatch.setattr(kg, "_ensure_toolchain_on_path", lambda: None)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)   # registered for restore
    monkeypatch.delenv("TESSERA_WINDOW_GEMV_PF", raising=False)
    monkeypatch.delenv("TESSERA_WINDOW_GEMV_VERBOSE", raising=False)
    if override is not None:
        monkeypatch.setenv(backend_module.PLATFORM_TOKEN_ENV, override)
    kg._ext.cache_clear()
    try:
        kg._ext()
    except backend_module.PlatformMismatchError:
        # The build ran; the load did not.  A caller asking about the FLAGS
        # still gets them -- that the refusal happens after the compile is
        # exactly what makes the override a usable compile gate.
        if expect_refusal:
            raise
    else:
        assert not expect_refusal, "the loader accepted a library built for another platform"
    finally:
        kg._ext.cache_clear()
    return recorded


# --------------------------------------------------------------------------
# toolchain_report()
# --------------------------------------------------------------------------

def test_the_report_names_hipcc_on_hip(monkeypatch, tmp_path):
    rocm = tmp_path / "rocm"
    (rocm / "bin").mkdir(parents=True)
    hipcc = rocm / "bin" / "hipcc"
    hipcc.write_text("#!/bin/sh\necho 'HIP version: 7.14.60850-0000000'\n")
    hipcc.chmod(0o755)
    monkeypatch.setenv("ROCM_HOME", str(rocm))
    report = backend_module.toolchain_report(_hip_torch())
    assert report["backend"] == "hip"
    assert report["hipcc"] == str(hipcc)
    assert report["compiler"] == str(hipcc)
    assert "HIP version" in (report["hipcc_version"] or "")
    assert report["platform_token"] == "gfx1201"
    assert "nvcc" not in report


def test_system_hipcc_uses_a_private_shim_without_math_h_and_preserves_opt_rocm(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from pathlib import Path
    from torch.utils import cpp_extension

    # 1. System /usr-style root containing include/math.h gets a private shim
    #    under XDG_CACHE_HOME that never exposes the directory holding math.h
    #    to -isystem, and leaves ROCM_PATH unset across repeated calls so hipcc
    #    keeps Clang's built-in device-library search.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    sys_root = tmp_path / "usr"
    (sys_root / "bin").mkdir(parents=True)
    (sys_root / "include" / "hip").mkdir(parents=True)
    (sys_root / "include" / "math.h").write_text("/* system math.h */\n")
    hipcc = sys_root / "bin" / "hipcc"
    hipcc.write_text("#!/bin/sh\necho system-hipcc\n")
    hipcc.chmod(0o755)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "ninja").touch(mode=0o755)
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setitem(sys.modules, "ninja", None)
    monkeypatch.setenv("PATH", str(sys_root / "bin"))
    for name in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH"):
        monkeypatch.setenv(name, "")
    for name, value in (("ROCM_HOME", None), ("HIP_HOME", None), ("IS_HIP_EXTENSION", False)):
        monkeypatch.setattr(cpp_extension, name, value)

    backend_module.ensure_toolchain_on_path(_hip_torch())
    shim = Path(cpp_extension.ROCM_HOME)
    assert shim != sys_root
    assert os.environ["ROCM_HOME"] == str(shim)
    assert os.environ["ROCM_PATH"] == ""
    assert cpp_extension.IS_HIP_EXTENSION
    assert (shim / "bin" / "hipcc").resolve() == hipcc.resolve()
    assert (shim / "include" / "hip").resolve() == (sys_root / "include" / "hip").resolve()
    assert not (shim / "include" / "math.h").exists()
    # A second call in the same process (or a child inheriting ROCM_HOME=shim)
    # must remain idempotent and keep ROCM_PATH unset.
    backend_module.ensure_toolchain_on_path(_hip_torch())
    assert cpp_extension.ROCM_HOME == str(shim)
    assert os.environ["ROCM_HOME"] == str(shim)
    assert os.environ["ROCM_PATH"] == ""
    assert shim.is_relative_to(tmp_path / "cache")
    assert backend_module.shutil.which("ninja") == str(venv / "bin" / "ninja")
    report = backend_module.toolchain_report(_hip_torch())
    assert report["complete"] and report["hipcc_version"] == "exit=0: system-hipcc"

    # 2. Standard /opt/rocm-style root (no include/math.h) is adopted directly
    #    and an explicit ROCM_PATH is never overwritten.
    opt_rocm = tmp_path / "opt-rocm"
    (opt_rocm / "bin").mkdir(parents=True)
    (opt_rocm / "include" / "hip").mkdir(parents=True)
    opt_hipcc = opt_rocm / "bin" / "hipcc"
    opt_hipcc.write_text("#!/bin/sh\necho opt-hipcc\n")
    opt_hipcc.chmod(0o755)
    monkeypatch.setenv("ROCM_HOME", "")
    monkeypatch.setenv("ROCM_PATH", str(opt_rocm))
    for name, value in (("ROCM_HOME", None), ("HIP_HOME", None), ("IS_HIP_EXTENSION", False)):
        monkeypatch.setattr(cpp_extension, name, value)
    backend_module.ensure_toolchain_on_path(_hip_torch())
    assert cpp_extension.ROCM_HOME == str(opt_rocm)
    assert os.environ["ROCM_HOME"] == str(opt_rocm)
    assert os.environ["ROCM_PATH"] == str(opt_rocm)


def test_the_report_names_nvcc_on_cuda(monkeypatch, tmp_path):
    """The CUDA branch is the resolver that was already there, unchanged."""
    pytest.importorskip("torch")   # the resolver adopts cpp_extension.CUDA_HOME
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "CUDA_HOME", getattr(cpp_extension, "CUDA_HOME", None))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    toolkit = tmp_path / "cuda"
    (toolkit / "bin").mkdir(parents=True)
    nvcc = toolkit / "bin" / "nvcc"
    nvcc.write_text("#!/bin/sh\necho 'fake nvcc'\n")
    nvcc.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    report = backend_module.toolchain_report(_cuda_torch())
    assert report["backend"] == "cuda"
    assert report["nvcc"] == str(nvcc)
    assert report["compiler"] == str(nvcc)
    assert report["platform_token"] == "sm_121"


def test_the_report_survives_a_box_with_no_device(monkeypatch, tmp_path):
    """A diagnosis must outlive its subject."""
    torch = _hip_torch()

    def no_device(device=0):
        raise RuntimeError("no HIP-capable device is visible")

    torch.cuda.get_device_properties = no_device
    report = backend_module.toolchain_report(torch)
    assert report["backend"] == "hip"
    assert report["platform_token"] is None


# --------------------------------------------------------------------------
# platform_backs()
# --------------------------------------------------------------------------

def _contract():
    from tessera.serving.contract import load_serving_contract

    return load_serving_contract()


def test_the_packaged_contract_answers_for_every_platform_it_publishes():
    contract = _contract()
    for token, platform in contract["lane_eligibility"]["platforms"].items():
        for family, operator in platform["executes"].items():
            backed = operator is not None
            assert backend_module.platform_attests(family, token, contract) is backed
            assert backend_module.platform_backs(family, token, contract) is backed


def test_the_two_questions_are_one_reader_and_two_answers():
    """``platform_backs`` is ``contract.platform_backs`` -- the same function.

    They differ only on ``unstated``, and that difference is the point: the
    refusal question answers True for a platform the document has not reached
    (a silence is not a refusal), the attestation question answers False (a
    producer never asserts a serving fact it did not read).  One reader
    underneath, so the build and the serve cannot disagree about the platform
    axis.
    """
    from tessera.serving import contract as contract_module

    contract = _contract()
    unknown = "gfx9999"
    for family in ("TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"):
        assert contract_module.platform_execution_contract(
            family, unknown, contract)[0] == contract_module.PLATFORM_UNSTATED
        assert backend_module.platform_backs(family, unknown, contract) is True
        assert backend_module.platform_attests(family, unknown, contract) is False


def test_a_family_the_contract_does_not_publish_is_refused_by_name():
    """``contract.platform_execution_contract`` raises on an unknown family
    rather than answering it, and both wrappers inherit that."""
    with pytest.raises(KeyError, match="TESSERA_MADE_UP"):
        backend_module.platform_attests("TESSERA_MADE_UP", "sm_121", _contract())


def test_the_token_the_build_mints_is_the_key_the_contract_publishes():
    """The join #452 exists to make possible: one string, both sides.

    ``gcn_arch_token`` parses what torch reports; the contract's platform axis
    is keyed on the same spelling and echoes it back in ``gcn_arch``.  If the
    two ever diverged, a build would compile for a platform no cell could be
    looked up by.
    """
    platforms = _contract()["lane_eligibility"]["platforms"]
    for name in ("gfx1151:sramecc+:xnack-", "gfx1201:sramecc+:xnack-"):
        token = backend_module.gcn_arch_token(name)
        assert token in platforms
        assert platforms[token]["gcn_arch"] == token


# --------------------------------------------------------------------------
# what the platform identity may NOT come from
# --------------------------------------------------------------------------

_VLLM_PLATFORM_HELPERS = ("get_device_name", "get_device_uuid", "vllm.platforms")


def test_no_source_file_reaches_for_a_vllm_platform_helper():
    """``vllm.platforms.rocm.get_device_name``/``get_device_uuid`` are
    ``@with_amdsmi_context`` and raise wherever ``amdsmi`` has no driver --
    WSL2 is one such place.  Identity comes from torch; ``amdsmi`` is for
    power.  A grep is the honest form of "no code path calls it", because a
    call reached only on a ROCm box cannot be proven absent by importing.
    """
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in _VLLM_PLATFORM_HELPERS:
            for match in re.finditer(re.escape(name), text):
                line = text[:match.start()].count("\n") + 1
                source_line = text.splitlines()[line - 1]
                if source_line.lstrip().startswith("#") or '``' in source_line:
                    continue          # prose saying why it is not used
                offenders.append(f"{path.relative_to(ROOT)}:{line}: {source_line.strip()}")
    assert not offenders, (
        "the platform identity must come from torch, never from vLLM's amdsmi-backed "
        f"platform helpers: {offenders}")


def test_the_backend_module_needs_no_vllm_at_all(monkeypatch):
    """The stub form: a vLLM whose platform helpers explode, and a token
    that comes back anyway."""
    exploding = types.ModuleType("vllm.platforms.rocm")

    def boom(*args, **kwargs):
        raise RuntimeError("AmdSmiLibraryException(34): no driver")

    exploding.get_device_name = boom
    exploding.get_device_uuid = boom
    platforms = types.ModuleType("vllm.platforms")
    platforms.rocm = exploding
    vllm = types.ModuleType("vllm")
    vllm.platforms = platforms
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", exploding)

    assert backend_module.platform_token(torch=_hip_torch()) == "gfx1201"
    assert backend_module.probed_platform_token(torch=_hip_torch()) == "gfx1201"


# --------------------------------------------------------------------------
# the hipified source is a build intermediate, never a tree artifact
# --------------------------------------------------------------------------

def test_the_checkout_holds_no_hipified_source():
    found = sorted(p.relative_to(ROOT) for p in (SRC / "serving" / "csrc").glob("*.hip"))
    assert not found, (
        f"{found} is torch's hipify output, written beside the .cu at build time; it is a "
        "build intermediate and never a tree artifact")


def test_the_hipified_source_is_ignored_by_git():
    """Stated answer to #452's 'redirected or gitignored -- state which': BOTH.

    The HIP loaders hand torch a copy in the build directory (#2544), so the
    hipified file lands there, and this line catches any loader that builds
    in place.
    """
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "src/tessera/serving/csrc/*.hip" in ignored


# --------------------------------------------------------------------------
# one home for the platform token
# --------------------------------------------------------------------------

def test_the_certification_harness_reads_its_platform_token_from_this_module():
    """``tools/tessera_attest.py`` minted its own token before #452.

    A receipt claims a cell for a platform string and the build keys its
    directory on one; two implementations of "what platform is this" is how a
    receipt comes to certify a platform the build never targeted.  The
    harness keeps its own vocabulary (``platform_token_of``) and this module
    keeps the answer.
    """
    import importlib.util

    path = ROOT / "tools" / "tessera_attest.py"
    spec = importlib.util.spec_from_file_location("tessera_attest_for_backend_test", path)
    attest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(attest)

    assert attest.platform_token_of is backend_module.gcn_arch_token
    assert attest.cuda_platform_token(12, 1) == backend_module.capability_token((12, 1))
    body = path.read_text(encoding="utf-8")
    assert "re.compile" not in body, (
        "the harness parses no platform token of its own; backend.gcn_arch_token is "
        "the one parser")


def test_an_arch_name_that_is_not_a_gfx_token_is_refused():
    """An ``sm_`` spelling arriving here read the wrong device property."""
    with pytest.raises(backend_module.PlatformTokenError, match="gcnArchName"):
        backend_module.gcn_arch_token("NVIDIA GB10")
    with pytest.raises(backend_module.PlatformTokenError, match="gcnArchName"):
        backend_module.gcn_arch_token("sm_121")


def test_backend_and_contract_share_platform_token_rules():
    """Rule 4 (#2394): backend and serving/contract share GFX_ARCH_RE and cuda_capability_token."""
    from tessera import arithmetic_models

    assert backend_module.gcn_arch_token.__globals__["_GFX_TOKEN"] is arithmetic_models.GFX_ARCH_RE
    assert backend_module.capability_token((12, 1)) == "sm_121"
    for bad in ((1, 21), (0, 0), (12, -1)):
        with pytest.raises(ValueError, match="compute_capability"):
            backend_module.capability_token(bad)


def test_routed_jit_uses_the_torch_compiler_standard(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tessera import regdirect_routed as rr
    from tessera.serving import backend

    monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(backend, "backend", lambda _torch: "cuda")
    monkeypatch.setattr(backend, "probed_platform_token", lambda *a, **kw: "sm_121")
    monkeypatch.setattr(backend, "ensure_toolchain_on_path", lambda _torch: None)
    monkeypatch.setattr(backend, "pin_build_arch", lambda *_: None)
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: kwargs["extra_cuda_cflags"])

    flags = rr._ext.__wrapped__()
    assert [flag for flag in flags if flag.startswith("-std=")] == []
    assert "arch=compute_121,code=sm_121" in flags


@pytest.mark.parametrize("kind", ["window", "regdirect", "fp8-quantizer"])
def test_extension_follows_device_and_checks_the_build_target(monkeypatch, tmp_path, kind):
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tessera import kernel_window_gemv, regdirect_routed

    loader = {"window": kernel_window_gemv._ext, "regdirect": regdirect_routed._ext,
              "fp8-quantizer": resolve_name("tessera.two_term_fp8_cuda:_ext")}[kind]
    current = 1
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, (6, 9)[device]))
    monkeypatch.setattr(backend_module, "ensure_toolchain_on_path", lambda *_: None)
    monkeypatch.setattr(cpp_extension, "load", lambda **kw: kw["extra_cuda_cflags"])
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.delenv("TESSERA_LOAD_BUILT", raising=False)
    loader.cache_clear()
    try:
        first = loader()
        assert "arch=compute_89,code=sm_89" in first
        current = 0
        assert "arch=compute_86,code=sm_86" in loader()
        assert loader(device=torch.device("cuda:1")) is first
        monkeypatch.setenv(backend_module.PLATFORM_TOKEN_ENV, "sm_89")
        with pytest.raises(backend_module.PlatformMismatchError):
            loader()
    finally:
        loader.cache_clear()


@pytest.mark.parametrize("device", ["cpu", "cpu:0", "meta", False, True])
def test_platform_probe_rejects_non_cuda_devices(monkeypatch, device):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
    for value in (device, torch.device(device)) if isinstance(device, str) else (device,):
        with pytest.raises(ValueError, match="Expected a cuda device"):
            backend_module.probed_platform_token(value)
        assert backend_module.platform_of_this_process(torch, value) is None


def test_loader_accepts_device_strings(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, (6, 9)[i]))
    assert backend_module.load_for_device("cuda:1", backend_module.probed_platform_token) == "sm_89"
    assert backend_module.load_for_device("cpu:1", lambda: "host") == "host"


def test_regdirect_inventory_holds_only_the_projection_planes():
    torch = pytest.importorskip("torch")
    from tessera.regdirect_routed import PAYLOAD_FIELDS

    owner = resolve_name("tessera.regdirect_op:ResidentRegDirect")
    planes = [torch.ones(1) for _ in PAYLOAD_FIELDS]
    resident = types.SimpleNamespace(gate_up=planes, down=planes, resources=types.SimpleNamespace(empty=torch.empty(0)))
    held = dict(owner.named_tensors(resident))
    assert len(held) == 2 * len(planes) and all(t.numel() for t in held.values())


@pytest.mark.parametrize("entry,extension", [
    ("tessera.regdirect_op:routed_regdirect_classes", "tessera.routed_fused"),
    ("tessera.serving.tied_vocab:_fused_gather", "tessera.routed_fused"),
    ("tessera.serving.tied_vocab:_fused_gather_e2m1", "tessera.routed_fused_e2m1"),
    ("tessera.serving.bf16_route:_materialised_path", "tessera.kernel_window_gemv"),
    ("tessera.serving.bf16_route:holder_decode", "tessera.kernel_window_gemv"),
    ("tessera.serving.fp8_gemv:_materialised_path", "tessera.kernel_window_gemv"),
    ("tessera.serving.fp8_gemv:holder_decode", "tessera.kernel_window_gemv"),
])
def test_native_call_uses_tensor_device(monkeypatch, entry, extension):
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode
    from tessera.regdirect_routed import PAYLOAD_FIELDS

    class Load(Exception):
        pass

    def load(*args, device=None):
        raise Load(device)

    op = resolve_name(entry)
    monkeypatch.setattr(extension + "._ext", load)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with FakeTensorMode(), pytest.raises(Load) as called:
        x = torch.empty(1, 1, 1, device="cuda:1", dtype=torch.int32)
        if entry.endswith("routed_regdirect_classes"):
            kernel = types.SimpleNamespace(work_shape=lambda *a: (1, 1), prepare_input=lambda *a: (x, None))
            dispatch = resolve_name("tessera.routed_class_dispatch")
            resources = dispatch._make_dispatch_resources(x.device, kernel)
            key = dispatch._retain_dispatch_resources(resources)
            monkeypatch.setattr(dispatch, "_routing_tables", lambda *a: types.SimpleNamespace(routes=1))
            monkeypatch.setattr(dispatch, "dispatch_class_projection", lambda *a, **kw: None)
            planes = [x] * len(PAYLOAD_FIELDS)
            op._init_fn(x, x.view(1, 1), x.view(1, 1), None, planes, planes, [], [], [0], [1], [0], key, False, 1.)
        elif "tied_vocab" in entry:
            monkeypatch.setattr("tessera.serving.tied_vocab.validate_fused_gather_metadata", lambda *a, **kw: 64)
            if entry.endswith("e2m1"):
                plane = x.new_empty((1, 4), dtype=torch.uint8)
                op._init_fn(*([x] * 5), plane, *([x] * 4), 2, 1)
            else:
                op._init_fn(*([x] * 8), 2, 1, "value")
        elif entry.endswith("holder_decode"):
            op(types.SimpleNamespace(device=torch.device("cuda"), op_args=lambda: ([x], [], 1, 1)))
        elif entry == "tessera.serving.bf16_route:_materialised_path":
            op(x, [torch.empty(1)], [], 1)
        else:
            op(x, x, x, [x], [], 1)
    assert called.value.args == (1,)
