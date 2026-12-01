"""Standalone RDNA activation quantizers for contiguous BF16 and FP16 matrices."""
from functools import cache
from hashlib import sha256
from pathlib import Path

from .jit_build_lock import GUARDED_BUILD_SUFFIX, jit_build_lock
from .serving.backend import offload_flags, pin_build_arch, probed_platform_token


@cache
def _load(arch):
    from torch.utils.cpp_extension import _get_build_directory, load

    csrc = Path(__file__).resolve().parent / "serving" / "csrc"
    source = csrc / "rdna_quant.hip"
    contents = (source.read_bytes(), (csrc / "rdna_quant.cuh").read_bytes(),
                (csrc / "rdna_wmma.cuh").read_bytes())
    digest = sha256(b"".join(sha256(data).digest() for data in contents)).hexdigest()
    name = f"tessera_rdna_quant_{arch}_{digest}"
    build = _get_build_directory(name + GUARDED_BUILD_SUFFIX, verbose=False)
    with jit_build_lock(build):
        pin_build_arch(arch)
        return load(name=name, sources=[str(source)], build_directory=build,
                    extra_cuda_cflags=[*offload_flags(arch), "-O2", "-fno-fast-math"])


def _extension(x):
    import torch

    if not x.is_cuda or not torch.version.hip:
        raise ValueError("RDNA quantization requires a ROCm tensor")
    return _load(probed_platform_token(x.device, torch))


def fp8_per_token_dynamic(x):
    """Return E4M3FN activations [M, K] and FP32 scales [M, 1]."""
    return _extension(x).fp8_per_token_dynamic(x)


def e2m1_group16_ue4m3_static(x, global_scale: float):
    """Return packed E2M1 bytes [M, K/2] and linear UE4M3 scale bytes [M, K/16]."""
    return _extension(x).e2m1_group16_ue4m3_static(x, global_scale)
