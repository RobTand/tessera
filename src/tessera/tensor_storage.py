"""Checks for kernels that read or write tensor storage directly."""
from .errors import GrammarError


def require_physical(**fields):
    for name, tensor in fields.items():
        if tensor.is_neg():
            raise GrammarError(f"{name}: raw storage cannot represent a lazy negative view")


def _occupies(tensor, start, end):
    """Does any element of this view occupy a byte in [start, end)?"""
    first = tensor.data_ptr()
    if first >= end:
        return False
    if tensor.is_contiguous():
        return start < first + tensor.nbytes
    width = tensor.element_size()
    dims = sorted(((stride, size) for stride, size in zip(tensor.stride(), tensor.shape)
                   if stride and size > 1), reverse=True)
    span = sum((size - 1) * stride for stride, size in dims)

    def intersects(axis, lo, hi, extent):
        # lo and hi are inclusive element offsets. Both ends of each view are occupied.
        if hi < 0 or lo > extent:
            return False
        if lo <= 0 or extent <= hi:
            return True
        stride, size = dims[axis]
        inner = extent - (size - 1) * stride
        lower = max(0, (lo - inner + stride - 1) // stride)
        upper = min(size - 1, hi // stride)
        return any(intersects(axis + 1, lo - i * stride, hi - i * stride, inner)
                   for i in range(lower, upper + 1))

    return intersects(0, (start - first) // width, (end - 1 - first) // width, span)


def require_disjoint(name, out, **inputs):
    """Check the occupied bytes of each original view against a contiguous output."""
    if not out.is_contiguous():
        raise GrammarError(f"{name}: writable storage must be contiguous")
    if not out.numel():
        return
    start = out.data_ptr()
    end = start + out.nbytes
    for field, tensor in inputs.items():
        if tensor is None or tensor.device != out.device or not tensor.numel():
            continue
        if _occupies(tensor, start, end):
            raise GrammarError(f"{name} overlaps {field}")
