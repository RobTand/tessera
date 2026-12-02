"""Shared fixtures for routed window classes tests."""
import torch
from tessera import routed_fused as rf
from tessera.window_gemm_grouped import PreparedGroupedWindowGemm


def descriptors(extents=((0, 2, 768), (2, 4, 1024))):
    return [{"start": start, "end": end, "q256": {"w13": [q, q], "w2": [q]}}
            for start, end, q in extents]


def projection(rates=(3, 3, 4, 4), *, family="value", cols=128, rows=128):
    widths = [16 * rate * cols * ((rows + 511) // 512) for rate in rates]
    offsets = [0]
    for width in widths:
        offsets.append(offsets[-1] + width)
    e = len(rates)
    return PreparedGroupedWindowGemm(
        words_all=torch.arange(offsets[-1], dtype=torch.int32),
        table_all=(torch.zeros(e, rf.TABLE_ENTRIES, dtype=torch.bfloat16)
                   if family == "value" else torch.empty(0, dtype=torch.bfloat16)),
        codes_all=(torch.empty(0, dtype=torch.uint8) if family == "value" else
                   torch.arange(rf.TABLE_ENTRIES, dtype=torch.int32).to(torch.uint8).expand(e, -1).clone()),
        native_all=(torch.empty(0, dtype=torch.uint8) if family == "value" else
                    torch.arange(256, dtype=torch.int32).to(torch.uint8).expand(e, -1).clone()),
        scale_all=torch.ones(e, rows),
        runs_all=torch.tensor([[r, 0, cols, 0] for r in rates], dtype=torch.int32),
        init_all=torch.zeros(e, cols, dtype=torch.int32), has_init=torch.zeros(e, dtype=torch.int32),
        word_off=torch.tensor(offsets[:-1], dtype=torch.int32),
        tile_words=torch.tensor([16 * r * cols for r in rates], dtype=torch.int32),
        total_words=torch.tensor(widths, dtype=torch.int32), run_off=torch.arange(e + 1, dtype=torch.int64),
        perm_all=torch.arange(cols, dtype=torch.int32).expand(e, -1).clone(),
        rows=rows, cols=cols, experts=e, window_bits=14, family=family,
        block_m=32, block_n=64, block_k=64)


def allow_cpu(monkeypatch):
    monkeypatch.setattr(rf, "fused_routed_window_supported", lambda *args: None)
    monkeypatch.setattr(rf, "_ext", lambda library: object())
    monkeypatch.setattr(rf, "_make_dispatch_resources", lambda device, kernel: rf._DispatchResources(
        (object(), object()), object(), (object(), object()),
        torch.empty(0, dtype=torch.float32, device=device), kernel))
