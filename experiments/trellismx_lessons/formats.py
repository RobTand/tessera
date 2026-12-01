"""Operand and scale contracts for the TrellisMX comparison."""
import torch

from tessera.diagonals import hadamard_block

FP8 = torch.float8_e4m3fn


def halves():
    state = torch.arange(65536, dtype=torch.int64)
    word = ((state * 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60
    return (word.to(torch.int16).view(torch.float16),
            (word >> 16).to(torch.int16).view(torch.float16))


def npk_bytes():
    low, high = halves()
    byte = ((low + high).float() * 2).to(FP8).view(torch.uint8)
    return torch.where(byte == 128, 0, byte)


def rotate(x, block, signs):
    signed = (x.float() * signs).reshape(-1, block)
    return (signed @ hadamard_block(block, x.device)).reshape_as(x)


def land_scale(scale, plane):
    scale = torch.where(scale > 0, scale, 1.).float()
    if plane == "channel":
        return scale, scale
    if plane != "mx":
        raise ValueError(plane)
    # Choose the nearest positive power in linear space (least-squares fit).
    low = torch.floor(torch.log2(scale))
    exp = (low + (scale > 1.5 * torch.exp2(low))).clamp(-127, 127)
    stored = (exp + 127).to(torch.uint8)
    return stored, torch.exp2(stored.float() - 127).repeat_interleave(32, -1)


def weight_scale(weights, plane, sigma, reach):
    width = weights.shape[-1] if plane == "channel" else 32
    groups = weights.reshape(weights.shape[0], -1, width)
    scale = torch.maximum(groups.square().mean(-1).sqrt() / sigma, groups.abs().amax(-1) / reach)
    return land_scale(scale, plane)


def activation(x, contract):
    if contract == "A16":
        return x.bfloat16().float()
    if contract == "T-A8-2term":
        hi = activation(x, "T-A8")
        return hi + activation(x - hi, "T-A8")
    group = x.reshape(-1, 32) if contract == "MX-A8" else x
    maximum = group.abs().amax(-1, keepdim=True)
    if contract == "MX-A8":
        # Round up the scale so the largest value fits E4M3.
        scale = torch.exp2(torch.ceil(torch.log2(maximum / 448.)).clamp(-127, 127))
    elif contract == "T-A8":
        scale = torch.where(maximum > 0, maximum / 448., 1.)
    else:
        raise ValueError(contract)
    return ((group / scale).clamp(-448, 448).to(FP8).float() * scale).reshape_as(x)
