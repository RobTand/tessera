"""Prepare local expert rows and storage IDs for routing."""

import torch


def local_t2_rows(moe) -> bool:
    """IMG-N preserves token order without data, prefill context or sequence parallelism."""
    return (getattr(moe, "dp_size", None) == getattr(moe, "pcp_size", None) == 1
            and getattr(moe, "is_sequence_parallel", None) is False)


def validate_padding(padding, rows: int, device: torch.device):
    if padding is None:
        return None
    if not isinstance(padding, torch.Tensor):
        got = type(padding).__name__
    elif (padding.shape == (rows,) and padding.dtype == torch.bool
          and padding.is_contiguous() and padding.device == device):
        return padding
    else:
        got = (f"{padding.dtype} {tuple(padding.shape)} on {padding.device}, "
               f"contiguous={padding.is_contiguous()}")
    raise ValueError(f"is_padding expected contiguous torch.bool ({rows},) on {device}, got {got}")


def runtime_padding_mask(rows: int, device: torch.device, *, local_rows: bool):
    if not local_rows:
        return None
    from vllm import envs
    if not getattr(envs, "VLLM_MOE_SKIP_PADDING", False):
        return None
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available():
        return validate_padding(getattr(get_forward_context(), "is_padding", None), rows, device)
    return None


def require_routing_shape(moe, x, expert_ids, routing_weights):
    top_k = int(moe.experts_per_token)
    if x.ndim != 2 or expert_ids.shape != (x.shape[0], top_k):
        raise ValueError(f"expected expert_ids[tokens, experts_per_token={top_k}] for x[tokens, hidden], "
                         f"got {expert_ids.shape} for {x.shape}")
    if routing_weights.shape != expert_ids.shape:
        raise ValueError(f"routing_weights {routing_weights.shape} must match expert_ids {expert_ids.shape}")


def local_routed_inputs(moe, x, expert_ids, routing_weights):
    """Remove padded contributions before the native expert lookup."""
    padding = runtime_padding_mask(x.shape[0], x.device, local_rows=local_t2_rows(moe))
    if padding is None:
        return x, expert_ids, routing_weights
    pad = padding[:, None]
    return x.masked_fill(pad, 0), expert_ids.masked_fill(pad, 0), routing_weights.masked_fill(pad, 0)


def storage_expert_ids(inverse, expert_ids):
    """Map router IDs ``[T, top_k]`` to storage IDs through the one device inverse.

    ``index_select`` rejects negative IDs rather than wrapping them like
    advanced indexing.  Positions, and so routing weights, are unchanged.
    """
    return inverse.index_select(0, expert_ids.reshape(-1)).reshape_as(expert_ids)
