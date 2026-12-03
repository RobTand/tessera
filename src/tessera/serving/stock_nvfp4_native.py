"""Build the stock-layout kernels before capture and expose the routed T2 launch."""

import torch

from tessera.serving.ext import STOCK_NVFP4_T2_OP

from .nvfp4_quant import ROUTE_CAPACITIES as ROUTE_CAPACITIES, extension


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
