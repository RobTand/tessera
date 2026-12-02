"""Shared fixtures for piece major reader boundaries tests."""
import torch
from tessera import kernel_window_gemv as kw
LEGACY, PM = kw.WORD_LAYOUT_LEGACY, kw.WORD_LAYOUT_PIECE_MAJOR


def unit(family="e4m3", layout=LEGACY, cols=128, rate=4):
    rep = kw.Repacked(
        words=torch.arange(cols * 16 * rate, dtype=torch.int32), tile_words=cols * 16 * rate,
        n_tiles=1, rows=128, cols=cols, rows_p=512,
        perm=torch.arange(cols, dtype=torch.int32),
        runs=torch.tensor([[rate, 0, cols, 0]], dtype=torch.int32), rates=(rate,) * cols)
    if layout != LEGACY:
        rep = rep.with_word_layout(layout)
    return kw.WindowGemvUnit(
        rep=rep, table=torch.zeros(1 << 14, dtype=torch.bfloat16),
        scale=torch.ones(128), window_bits=14,
        plan=kw.default_plan(128, cols, M=1), family=family,
        codes_of_state=torch.zeros(1 << 14, dtype=torch.uint8) if family == "e4m3" else None,
        native=torch.arange(256, dtype=torch.uint8) if family == "e4m3" else None,
        initial_state=torch.arange(cols, dtype=torch.int32) + 17, row_offset=512)


def prepared(family="e4m3", layout=LEGACY):
    from tessera.window_gemm import prepare_window_gemm
    return prepare_window_gemm(unit(family, layout), quantizer=None)
