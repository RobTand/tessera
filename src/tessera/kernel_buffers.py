"""Check borrowed tensors before a kernel reads or writes their storage."""

import torch

from .errors import GrammarError


def _span(tensor):
    if tensor.is_contiguous():
        return tensor.nbytes
    return tensor.element_size() * (1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    ))


def _overlaps(out, tensor):
    if not out.is_contiguous() and tensor.is_contiguous():
        out, tensor = tensor, out
    start, first = out.data_ptr(), tensor.data_ptr()
    end = start + _span(out)
    if first >= end or first + _span(tensor) <= start:
        return False
    if tensor.is_contiguous() or tensor.ndim != 2:
        return True

    # Check the last element before end in each row. Earlier elements end sooner.
    rows, cols = tensor.shape
    row_stride, col_stride = tensor.stride()
    if rows > cols:
        rows, cols, row_stride, col_stride = cols, rows, col_stride, row_stride
    width = tensor.element_size()
    if col_stride == 0:
        cols, col_stride = 1, 1
    step = col_stride * width
    for row in range(rows):
        address = first + row * row_stride * width
        last = min(cols - 1, (end - 1 - address) // step)
        if last >= 0 and address + last * step + width > start:
            return True
    return False


def require_resolved(tensor, name):
    if tensor is not None and tensor.is_neg():
        raise GrammarError(f"{name} must not be a negative view")


def require_kernel_buffers(inputs, **outputs):
    tensors = {name: t for name, t in inputs.items() if isinstance(t, torch.Tensor)}
    for name, out in outputs.items():
        if out is None:
            continue
        require_resolved(out, name)
        if out.numel():
            for field, tensor in tensors.items():
                if tensor.device != out.device or not tensor.numel():
                    continue
                if _overlaps(out, tensor):
                    raise GrammarError(f"{name} overlaps {field}")
        tensors[name] = out
    for name, tensor in tensors.items():
        require_resolved(tensor, name)
