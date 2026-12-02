"""Checks for kernels that read or write tensor storage directly."""
from .errors import GrammarError


def require_physical(**fields):
    for name, tensor in fields.items():
        if tensor.is_neg():
            raise GrammarError(f"{name}: raw storage cannot represent a lazy negative view")


def require_disjoint(name, out, **inputs):
    """Check the byte span of each original view, including its strides."""
    if not out.is_contiguous():
        raise GrammarError(f"{name}: writable storage must be contiguous")
    if not out.numel():
        return
    start = out.data_ptr()
    end = start + out.nbytes
    for field, tensor in inputs.items():
        if tensor is None or tensor.device != out.device or not tensor.numel():
            continue
        first = tensor.data_ptr()
        if first >= end:
            continue
        span = sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
        if start < first + (1 + span) * tensor.element_size():
            raise GrammarError(f"{name} overlaps {field}")
