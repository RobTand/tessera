"""Valid synthetic RDNA register-direct planes, in the order the custom ops take them."""
import torch


def rdna_planes(family, *, experts=1, projections=1, rows=64, rates=(1, 2), bits=10, inference=False):
    """Zero planes for W4A16, W4A8 or W4A4 whose index planes pass the pre-launch check.

    Every expert uses ``rates``, one per 16-column group, in sorted order.
    """
    g, tiles, e, p = len(rates), (rows + 63) // 64, experts, projections
    prefix = [0]
    for rate in rates:
        prefix.append(prefix[-1] + rate)
    span = (16 if family == "W4A4" else 32) * tiles * p * prefix[-1]
    with torch.inference_mode(inference):
        index = (torch.arange(g, dtype=torch.int32).repeat(e, 1), torch.tensor([prefix] * e, dtype=torch.int32),
                 torch.arange(e + 1, dtype=torch.int64) * span)
    words = torch.zeros(e * span, dtype=torch.int32)
    if family == "W4A4":
        return [words, torch.zeros(e, tiles, p, g, 16, dtype=torch.int16), *index,
                torch.zeros(1, p, 1 << bits, dtype=torch.uint8), torch.zeros(e, tiles, p, g, 32, dtype=torch.uint8),
                torch.zeros(e, p, 16, dtype=torch.uint8), torch.ones(e, p)]
    table = torch.zeros(1, p, 1 << bits, dtype=torch.bfloat16 if family == "W4A16" else torch.uint8)
    return [words, torch.zeros(e, tiles, p, g, 4, 16, dtype=torch.int16), *index, table, torch.ones(e, p, rows)]
