"""Build the stock-layout kernels before capture and expose the routed T2 launch."""
from functools import cache

import torch

from tessera.serving.ext import STOCK_NVFP4_MODULE_NAME, STOCK_NVFP4_T2_OP, native_source_path

from .backend import offload_flags, probed_platform_token

ROUTE_CAPACITIES = (16, 8, 4, 4)


def extension(device=None):
    token = probed_platform_token(device, torch)
    if token not in ("sm_120", "sm_121"):
        raise ValueError(f"{token} cannot run multi-term NVFP4. It requires sm_120a or sm_121a")
    return _load(token)


@cache
def _load(token):
    from torch.utils.cpp_extension import load

    suffix = "" if token == "sm_121" else "_sm120"
    name = f"{STOCK_NVFP4_MODULE_NAME}{suffix}"
    return load(name, [native_source_path(STOCK_NVFP4_MODULE_NAME)],
                extra_cuda_cflags=["-O3", "--fmad=false",
                                   *(f"-DROUTES_T{t}={routes}" for t, routes in enumerate(ROUTE_CAPACITIES, 1)),
                                   *offload_flags(token, joined=True, arch_specific=True)])


def bind(device):
    _LIBRARIES[device] = extension(device).routed_moe


_LIBRARIES = {}


@torch.library.custom_op(STOCK_NVFP4_T2_OP, mutates_args={"calls", "stages"}, device_types="cuda")
def run(x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, w13: list[torch.Tensor],
         w2: list[torch.Tensor], padding: torch.Tensor, calls: torch.Tensor,
         stages: torch.Tensor | None) -> torch.Tensor:
    return _LIBRARIES[x.device](x, ids, weights, *w13, *w2, 2, padding, calls, stages)


@run.register_fake
def _fake(x, ids, weights, w13, w2, padding, calls, stages):
    return torch.empty_like(x)
