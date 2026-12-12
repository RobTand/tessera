"""Quantize a CUDA activation and its FP32 residual in one launch."""
import os
from pathlib import Path

import torch

from .serving.ext import guarded_build_name, jit_build_directory, native_source_path
from .load_built import load_built
from .serving import backend


@backend.device_cache
def _ext(*, device=None):
    from torch.utils.cpp_extension import load

    name = "tessera_two_term_fp8_quant"
    target, probe = backend.device_probes(device)
    retained = load_built(name, torch=torch, platform_token=target, probed_platform_token=probe,
                          retained_flags_match=backend.retained_flags_match)
    if retained is not None:
        return retained
    backend.ensure_toolchain_on_path(torch)
    token = target(torch=torch)
    backend.pin_build_arch(token, torch)
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR") or Path.home() / "tmp/torch-ext-routed-fused")
    build = root / guarded_build_name(f"{name}_{token}")
    src = native_source_path(name)
    with jit_build_directory(build) as build:
        lib = load(name=name, sources=[src], build_directory=build,
                   extra_cuda_cflags=["-O3", "-lineinfo", *backend.offload_flags(token)])
    probed = backend.platform_of_this_process(torch, device)
    if token != probed:
        raise backend.PlatformMismatchError(f"{name} targets {token}, device reports {probed}")
    return lib


def _input_error(x: torch.Tensor, pad_zero_row: bool, *, require_contiguous: bool = False) -> str | None:
    if x.ndim != 2:
        return "expected a 2-D activation"
    rows, columns = x.shape
    if rows == 0 or columns == 0:
        return "rows and columns must be positive"
    if rows + pad_zero_row > torch.iinfo(torch.int32).max:
        return "padded rows exceed the CUDA grid limit"
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "expected BF16, FP16 or FP32 dtype"
    if x.layout != torch.strided:
        return "expected a strided activation"
    if require_contiguous and not x.is_contiguous():
        return "expected a contiguous activation"
    if not x.is_cuda or torch.version.hip:
        return "expected an NVIDIA CUDA activation"
    return None


def supports(x: torch.Tensor, *, pad_zero_row: bool = False) -> bool:
    """Return whether CUDA can quantize this activation after any required contiguous copy."""
    return _input_error(x, pad_zero_row) is None


def quantize_e4m3_two_term_packed(x: torch.Tensor, *, pad_zero_row: bool = False):
    """Quantize contiguous input into codes [2, rows + pad, K] and FP32 scales [2, rows]."""
    if reason := _input_error(x, pad_zero_row, require_contiguous=True):
        raise ValueError(reason)
    with torch.cuda.device(x.device):
        return backend.load_for_device(x.device, _ext).packed(x, pad_zero_row)


def quantize_e4m3_two_term_cuda(x: torch.Tensor, *, pad_zero_row: bool = False):
    """Return high codes, high scales, low codes and low scales. Pad only the codes."""
    codes, scales = quantize_e4m3_two_term_packed(x, pad_zero_row=pad_zero_row)
    hi, lo = codes.unbind()
    sh, sl = scales.unbind()
    return hi, sh, lo, sl
