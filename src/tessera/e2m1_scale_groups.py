"""Weight scale groups for the E2M1 WINDOW readers."""

from itertools import accumulate

E2M1_SCALE_GROUPS = (16, 32, 64, 128, 256)


def scale_group_reason(cols, half):
    if type(half) is not int or half not in E2M1_SCALE_GROUPS or cols <= 0 or cols % half:
        return f"half must be one of {E2M1_SCALE_GROUPS} and divide {cols} columns, got {half!r}"


def scale_plane_offsets(rows, cols, halves):
    """Byte boundaries of adjacent expert planes, with two indices per byte."""
    return tuple(accumulate((rows * (cols // k) // 2 for k in halves), initial=0))


def e2m1_plane_half(rows, cols, plane):
    """Recover the weight group width at tensor-only serving boundaries."""
    size = plane.numel()
    if rows > 0 and rows % 2 == 0 and size and plane.shape == (1, size):
        half, remainder = divmod((rows // 2) * cols, size)
        if not remainder and scale_group_reason(cols, half) is None:
            return half
    raise ValueError(f"invalid E2M1 scale plane {tuple(plane.shape)} for {rows} rows and {cols} columns")
