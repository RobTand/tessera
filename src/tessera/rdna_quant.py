"""Standalone RDNA activation quantizers for contiguous matrices."""
from functools import cache
from hashlib import sha256
from pathlib import Path

from .errors import GrammarError
from .rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS as SUPPORTED_RDNA_ARCHS
from tessera.serving.ext import (
    GUARDED_BUILD_SUFFIX,
    RDNA_QUANT_MODULE_PREFIX,
    RDNA_REGDIRECT_A4_MODULE_PREFIX,
    RDNA_REGDIRECT_BF16_MODULE_PREFIX,
    RDNA_REGDIRECT_E4M3_MODULE_PREFIX,
    jit_build_directory,
    refuse_build,
)
from .serving.backend import ensure_toolchain_on_path, offload_flags, pin_build_arch, probed_platform_token

__all__ = [
    "SUPPORTED_RDNA_ARCHS", "e2m1_group16_ue4m3_static", "fp8_per_token_dynamic",
    "e4m3_per_row_unfloored_t2", "e4m3_per_row_unfloored_t2_packed",
]


_QUANT_SOURCES = ("rdna_quant.cu", "rdna_quant.cuh")
_QUANT_THREADS = 256
_QUANT_MAX_GRID_X = (2**32 - 1) // _QUANT_THREADS
_RDNA_PREFIX_BY_ENTRY = {
    "rdna_quant.cu": RDNA_QUANT_MODULE_PREFIX,
    "rdna_regdirect.cu": RDNA_REGDIRECT_E4M3_MODULE_PREFIX,
    "rdna_regdirect_bf16.cu": RDNA_REGDIRECT_BF16_MODULE_PREFIX,
    "rdna_regdirect_a4.cu": RDNA_REGDIRECT_A4_MODULE_PREFIX,
}


def _window(window_bits):
    if type(window_bits) is not int or not 10 <= window_bits <= 14:
        raise GrammarError(f"RDNA window_bits must be an integer from 10 to 14, got {window_bits!r}")
    return 1 << window_bits


@cache
def _load(arch, sources=_QUANT_SOURCES, flags=()):
    import torch
    from torch.utils.cpp_extension import _get_build_directory, load

    csrc = Path(__file__).resolve().parent / "serving" / "csrc"
    files = [csrc / name for name in (*sources, "rdna_wmma.cuh")]
    entry = files[0].name
    prefix = _RDNA_PREFIX_BY_ENTRY.get(entry)
    if prefix is None:
        raise ValueError(f"undeclared RDNA native source {entry!r}")
    contents = [path.read_bytes() for path in files]
    digest = sha256(b"".join(sha256(data).digest() for data in contents)).hexdigest()
    build = _get_build_directory(f"{prefix}{arch}_{digest}" + GUARDED_BUILD_SUFFIX, verbose=False)
    with jit_build_directory(build) as build:
        # Hipify writes beside its inputs. Give each build its own writable copies so
        # read-only installs stay untouched and warm-cache loads keep their intermediates.
        for path, data in zip(files, contents):
            local = Path(build) / path.name
            if not local.exists() or local.read_bytes() != data:
                local.write_bytes(data)
        ensure_toolchain_on_path(torch)
        pin_build_arch(arch, torch)
        build_kwargs = dict(
            sources=[str(Path(build) / entry)],
            build_directory=build,
            extra_cuda_cflags=[*offload_flags(arch), "-O2", "-fno-fast-math", "-ffp-contract=off", *flags],
        )
        # Keep each extension's prefix statically legible to the serving inventory scanner.
        if entry == "rdna_quant.cu":
            return load(name=f"{RDNA_QUANT_MODULE_PREFIX}{arch}_{digest}", **build_kwargs)
        if entry == "rdna_regdirect.cu":
            return load(name=f"{RDNA_REGDIRECT_E4M3_MODULE_PREFIX}{arch}_{digest}", **build_kwargs)
        if entry == "rdna_regdirect_bf16.cu":
            return load(name=f"{RDNA_REGDIRECT_BF16_MODULE_PREFIX}{arch}_{digest}", **build_kwargs)
        return load(name=f"{RDNA_REGDIRECT_A4_MODULE_PREFIX}{arch}_{digest}", **build_kwargs)


def _extension(x, sources=_QUANT_SOURCES, flags=()):
    import torch

    module = Path(sources[0]).stem
    refuse_build(f"tessera_{module}")
    if not x.is_cuda or not torch.version.hip:
        raise ValueError(f"{module} requires a ROCm tensor, got {x.device} with HIP={torch.version.hip}")
    arch = probed_platform_token(x.device, torch)
    if arch not in SUPPORTED_RDNA_ARCHS:
        allowed = ", ".join(sorted(SUPPORTED_RDNA_ARCHS))
        raise ValueError(f"{module} requires one of {{{allowed}}}, got {arch}")
    return _load(arch, sources, flags)


def fp8_per_token_dynamic(x):
    """Return E4M3FN activations [M, K] and FP32 scales [M, 1]."""
    return _extension(x).fp8_per_token_dynamic(x)


def e2m1_group16_ue4m3_static(x, global_scale: float):
    """Return packed E2M1 bytes [M, K/2] and linear UE4M3 scale bytes [M, K/16]."""
    return _extension(x).e2m1_group16_ue4m3_static(x, global_scale)


def e4m3_per_row_unfloored_t2_packed(x, *, pad_zero_row: bool = False):
    """Return E4M3FN codes [2, rows + pad, K] and FP32 scales [2, rows]."""
    import torch

    if x.ndim != 2:
        raise ValueError("expected a 2-D activation")
    rows, columns = x.shape
    if rows == 0 or columns == 0:
        raise ValueError("rows and columns must be positive")
    if rows + pad_zero_row > _QUANT_MAX_GRID_X:
        raise ValueError("padded rows exceed the device grid limit")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("expected BF16, FP16 or FP32 dtype")
    if x.layout != torch.strided or not x.is_contiguous():
        raise ValueError("expected a strided, contiguous activation")
    return _extension(x).e4m3_per_row_unfloored_t2_packed(x, pad_zero_row)


def e4m3_per_row_unfloored_t2(x, *, pad_zero_row: bool = False):
    """Return high codes, high scales, low codes and low scales. Pad only the codes."""
    codes, scales = e4m3_per_row_unfloored_t2_packed(x, pad_zero_row=pad_zero_row)
    hi, lo = codes.unbind()
    sh, sl = scales.unbind()
    return hi, sh, lo, sl
