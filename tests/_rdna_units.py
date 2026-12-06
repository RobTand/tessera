"""Synthetic RDNA window units and the live-device gate, shared by the RDNA pricing tests."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
import torch

from tessera import kernel_window_gemv as kg
from tessera.compact_prep import WindowLutUnit
from tessera.rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS
from tessera.resident_pricing import NATIVE_WINDOW_BITS
from tessera.serving.backend import probed_platform_token
from window_pack_reference import pack_bitstream


def _pack_rep(codes: torch.Tensor, rates, device: torch.device) -> kg.Repacked:
    rep = pack_bitstream(codes, list(rates))
    return replace(
        rep,
        words=rep.words.to(device).contiguous(),
        perm=rep.perm.to(device).contiguous(),
        runs=rep.runs.to(device).contiguous(),
    )


def channel_unit(rows: int, cols: int, *, family: str, rates, window_bits: int = NATIVE_WINDOW_BITS,
                 seed: int = 0, device: torch.device = torch.device("cpu")) -> kg.WindowGemvUnit:
    gen = torch.Generator().manual_seed(seed)
    codes = torch.zeros((rows, cols), dtype=torch.int64)
    for col, rate in enumerate(rates):
        codes[:, col] = torch.randint(0, 1 << int(rate), (rows,), generator=gen, dtype=torch.int64)
    rep = _pack_rep(codes, rates, device)
    size = 1 << window_bits
    scale = (0.1 + 0.05 * torch.rand(rows, generator=gen, dtype=torch.float32)).to(device).contiguous()
    init = torch.randint(0, size, (cols,), generator=gen, dtype=torch.int32).to(device).contiguous()
    if family == "value":
        table = (torch.randn(size, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(device).contiguous()
        return kg.WindowGemvUnit(
            rep=rep, table=table, scale=scale, window_bits=window_bits, plan=kg.Plan(),
            family="value", initial_state=init, row_offset=0,
        )
    codes_of_state = torch.randint(0, 256, (size,), generator=gen, dtype=torch.uint8).to(device).contiguous()
    native = torch.arange(256, dtype=torch.uint8, device=device).contiguous()
    table = torch.zeros(size, dtype=torch.bfloat16, device=device).contiguous()
    return kg.WindowGemvUnit(
        rep=rep, table=table, scale=scale,
        window_bits=window_bits, plan=kg.Plan(),
        codes_of_state=codes_of_state, native=native,
        family="e4m3", initial_state=init, row_offset=0,
    )


def lut_unit(rows: int, cols: int, *, rates, window_bits: int = NATIVE_WINDOW_BITS,
             global_scale: float = 0.5, seed: int = 0,
             device: torch.device = torch.device("cpu")) -> WindowLutUnit:
    gen = torch.Generator().manual_seed(seed)
    pair_rows = rows // 2
    codes = torch.zeros((pair_rows, cols), dtype=torch.int64)
    for col, rate in enumerate(rates):
        codes[:, col] = torch.randint(0, 1 << int(rate), (pair_rows,), generator=gen, dtype=torch.int64)
    rep = _pack_rep(codes, rates, device)
    size = 1 << window_bits
    table = torch.randint(0, 256, (size,), generator=gen, dtype=torch.uint8).to(device).contiguous()
    scale_plane = torch.randint(0, 256, ((cols // 16) * pair_rows,), generator=gen, dtype=torch.uint8).to(device).contiguous()
    scale_lut = torch.randint(16, 80, (16,), generator=gen, dtype=torch.uint8).to(device).contiguous()
    init = torch.randint(0, size, (cols,), generator=gen, dtype=torch.int32).to(device).contiguous()
    return WindowLutUnit(
        rep=rep, codes=table, scale_plane=scale_plane, scale_lut=scale_lut,
        global_scale=float(global_scale), window_bits=window_bits,
        rows=rows, cols=cols, arity=2, half=16, initial_state=init, row_offset=0,
    )


def live_rdna() -> str:
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    token = probed_platform_token(torch.device("cuda:0"), torch)
    if token not in RDNA_REGDIRECT_PLATFORMS:
        pytest.skip(f"requires live ROCm gfx1151 or gfx1201, got {token}")
    return token


def table_sha256(unit) -> str:
    """The bytes a unit's decode table serves, keyed as ``unit_codec.served_table_sha256`` keys a wire."""
    if hasattr(unit, "codes"):
        table = unit.codes
    elif unit.family == "value":
        table = unit.table.view(torch.int16)
    else:
        table = unit.native[unit.codes_of_state.long()]
    return hashlib.sha256(table.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
