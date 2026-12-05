"""Token IDs of a resident vocabulary, shared by its gathers."""
import torch


def require_token_ids(ids, rows):
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"embedding token IDs require int32 or int64, got {ids.dtype}")
    torch._assert_async(((ids >= 0) & (ids < rows)).all(), "embedding token ID outside vocabulary")

