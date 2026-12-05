"""Token IDs and rows of a resident vocabulary, shared by the embedding loader and the RDNA gathers."""
import torch


def require_token_ids(ids, rows):
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"embedding token IDs require int32 or int64, got {ids.dtype}")
    torch._assert_async(((ids >= 0) & (ids < rows)).all(), "embedding token ID outside vocabulary")


def gather_rows(ids, rows, cols, native, reference):
    """Return the BF16 rows ``ids`` of a resident [rows, cols] vocabulary as [*ids.shape, cols].

    On a device, ``native(ids, out)`` reads the resident planes. On CPU, ``reference(tiles, rows)``
    decodes only the 64-row tiles that hold the IDs to FP32, and this function rounds as the
    RDNA kernels do: to nearest even, with every NaN as 0x7fff.
    """
    require_token_ids(ids, rows)
    flat = ids.resolve_neg().contiguous().view(-1)
    out = torch.empty((flat.numel(), cols), device=flat.device, dtype=torch.bfloat16)
    if flat.numel() and flat.device.type != "cpu":
        native(flat, out)
    elif flat.numel():
        tiles, local = torch.unique(flat.long() >> 6, return_inverse=True)
        index = (tiles[:, None] * 64 + torch.arange(64)).reshape(-1).clamp(max=rows - 1)
        values = reference(tiles.tolist(), index)[local * 64 + (flat.long() & 63)]
        out.copy_(values)
        out.view(torch.int16)[values.isnan()] = 0x7fff
    return out.reshape(*ids.shape, cols)
