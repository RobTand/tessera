"""Load the registered NVFP4 library and quantize contiguous BF16 rows."""
from functools import cache
import os

import torch

from tessera.e4m3_operands import E2M1_MMA_PLATFORMS
from tessera.load_built import ENV, RECORD_ENV, load_built
from tessera.serving.ext import STOCK_NVFP4_MODULE_NAME, native_source_path

from . import ext
from .platform_probe import offload_flags, probed_platform_token

ROUTE_CAPACITIES = (16, 8, 4, 4)


def extension(device=None):
    token = probed_platform_token(device, torch)
    if token not in E2M1_MMA_PLATFORMS:
        raise ValueError(f"{token} cannot run multi-term NVFP4. It requires sm_120a or sm_121a")
    # The retained-bank configuration is part of the key, so a changed bank is validated again.
    return _load(token, os.environ.get(ENV), os.environ.get(RECORD_ENV))


def cflags(token):
    """The nvcc flags of the one build of this library. A retained library must record the same list."""
    return ["-O3", "--fmad=false", *(f"-DROUTES_T{t}={routes}" for t, routes in enumerate(ROUTE_CAPACITIES, 1)),
            *offload_flags(token, joined=True, arch_specific=True)]


def retained_flags_match(token, flags):
    if flags != (jit := cflags(token)):
        raise RuntimeError(f"{STOCK_NVFP4_MODULE_NAME} for {token}: "
                           f"build.json cflags {flags} are not the JIT flags {jit}")
    return True


@cache
def _load(token, *configuration):
    from torch.utils.cpp_extension import _get_build_directory, load

    suffix = "" if token == "sm_121" else "_sm120"
    name = f"{STOCK_NVFP4_MODULE_NAME}{suffix}"
    # extension() probed the device for this token, and this loader does not read the build override.
    probe = lambda torch: token  # noqa: E731
    if (retained := load_built(name, torch=torch, platform_token=probe, probed_platform_token=probe,
                               retained_flags_match=retained_flags_match)) is not None:
        return retained
    build = _get_build_directory(ext.guarded_build_name(name), verbose=False)
    with ext.jit_build_directory(build) as workspace:
        return load(name, [native_source_path(STOCK_NVFP4_MODULE_NAME)], build_directory=workspace,
                    extra_cuda_cflags=cflags(token))


def require_terms(num_terms):
    if type(num_terms) is not int or num_terms not in (1, 2, 3, 4):
        raise ValueError("num_terms must be 1, 2, 3 or 4")


def require_input(x, num_terms):
    require_terms(num_terms)
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("x must be a nonempty 2-D tensor")
    if x.shape[1] % 64:
        raise ValueError("x width K must be a multiple of 64")
    if not x.is_contiguous() or not x.is_floating_point():
        raise ValueError("x must be contiguous and floating point")


def quantize_nvfp4_multi_term_cuda(x, num_terms):
    """Encode the BF16 rows in one launch. Check each active element for finiteness."""
    require_input(x, num_terms)
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("x must be CUDA BF16")
    return extension(x.device).quantize(x, num_terms)
