"""Checks for kernels that read or write tensor storage directly."""
from .errors import GrammarError


def require_physical(**fields):
    for name, tensor in fields.items():
        if tensor.is_neg():
            raise GrammarError(f"{name}: raw storage cannot represent a lazy negative view")


def word_scratch(scratch):
    buffers = scratch.get("plane_words") if scratch is not None else None
    if buffers is None:
        return {}
    src, dst, rev = buffers
    fields = dict(src=src, dst=dst, rev=rev)
    require_physical(**fields)
    return fields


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


def views_overlap(left, right):
    """Test the occupied bytes. Split a strided index table only when both views have gaps."""
    if right is None or left.device != right.device or not left.numel() or not right.numel():
        return False
    if left.is_contiguous():
        start = left.data_ptr()
        return _occupies(right, start, start + left.nbytes)
    if right.is_contiguous():
        return views_overlap(right, left)
    return any(views_overlap(left, part) for part in right.unbind())


def require_disjoint(name, out, **inputs):
    """Check the occupied bytes of each original view against a contiguous output."""
    if not out.is_contiguous():
        raise GrammarError(f"{name}: writable storage must be contiguous")
    for field, tensor in inputs.items():
        if views_overlap(out, tensor):
            raise GrammarError(f"{name} overlaps {field}")
