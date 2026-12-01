"""Standalone RDNA activation quantizers for contiguous BF16 and FP16 matrices."""
from functools import cache
from hashlib import sha256
from pathlib import Path

from .jit_build_lock import GUARDED_BUILD_SUFFIX, jit_build_lock
from .load_built import refuse_build
from .serving.backend import ensure_toolchain_on_path, offload_flags, pin_build_arch, probed_platform_token

SUPPORTED_RDNA_ARCHS = frozenset({"gfx1151", "gfx1201"})
__all__ = ["SUPPORTED_RDNA_ARCHS", "e2m1_group16_ue4m3_static", "fp8_per_token_dynamic"]


@cache
def _load(arch):
    import torch
    from torch.utils.cpp_extension import _get_build_directory, load

    csrc = Path(__file__).resolve().parent / "serving" / "csrc"
    source = csrc / "rdna_quant.cu"
    files = (source, csrc / "rdna_quant.cuh", csrc / "rdna_wmma.cuh")
    contents = [path.read_bytes() for path in files]
    digest = sha256(b"".join(sha256(data).digest() for data in contents)).hexdigest()
    name = f"tessera_rdna_quant_{arch}_{digest}"
    build = _get_build_directory(name + GUARDED_BUILD_SUFFIX, verbose=False)
    with jit_build_lock(build):
        # Hipify writes beside its inputs. Give each build its own writable copies so
        # read-only installs stay untouched and warm-cache loads keep their intermediates.
        for path, data in zip(files, contents):
            local = Path(build) / path.name
            if not local.exists() or local.read_bytes() != data:
                local.write_bytes(data)
        ensure_toolchain_on_path(torch)
        pin_build_arch(arch, torch)
        return load(name=name, sources=[str(Path(build) / source.name)], build_directory=build,
                    extra_cuda_cflags=[*offload_flags(arch), "-O2", "-fno-fast-math"])


def _extension(x):
    import torch

    refuse_build("tessera_rdna_quant")
    if not x.is_cuda or not torch.version.hip:
        raise ValueError(f"RDNA quantization requires a ROCm tensor, got {x.device} with HIP={torch.version.hip}")
    arch = probed_platform_token(x.device, torch)
    if arch not in SUPPORTED_RDNA_ARCHS:
        allowed = ", ".join(sorted(SUPPORTED_RDNA_ARCHS))
        raise ValueError(f"RDNA quantization requires one of {{{allowed}}}, got {arch}")
    return _load(arch)


def fp8_per_token_dynamic(x):
    """Return E4M3FN activations [M, K] and FP32 scales [M, 1]."""
    return _extension(x).fp8_per_token_dynamic(x)


def e2m1_group16_ue4m3_static(x, global_scale: float):
    """Return packed E2M1 bytes [M, K/2] and linear UE4M3 scale bytes [M, K/16]."""
    return _extension(x).e2m1_group16_ue4m3_static(x, global_scale)
