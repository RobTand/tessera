"""Check borrowed tensors before a kernel reads or writes their storage."""

import torch

from .errors import GrammarError


def _span(tensor):
    if tensor.is_contiguous():
        return tensor.nbytes
    return tensor.element_size() * (1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    ))


def require_kernel_buffers(inputs, **outputs):
    tensors = {name: t for name, t in inputs.items() if isinstance(t, torch.Tensor)}
    for name, out in outputs.items():
        if out is None:
            continue
        if out.is_neg():
            raise GrammarError(f"{name} must not be a negative view")
        if out.numel():
            start = out.data_ptr()
            end = start + _span(out)
            for field, tensor in tensors.items():
                if tensor.device != out.device or not tensor.numel():
                    continue
                first = tensor.data_ptr()
                if first < end and start < first + _span(tensor):
                    raise GrammarError(f"{name} overlaps {field}")
        tensors[name] = out
    for name, tensor in tensors.items():
        if tensor.is_neg():
            raise GrammarError(f"{name} must not be a negative view")
