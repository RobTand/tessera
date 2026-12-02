"""Shared fixtures for served e2m1 window tests."""
from __future__ import annotations
import torch
from tessera.container import parse, plane_ranges
from tessera.manifest import BodyKind, ScalePlaneKind
from tessera.planes import PlaneKind


def _fields(data, widths):
    """Independent bit reader: consecutive fields, most significant bit first."""
    cursor = 0
    for width in widths:
        value = 0
        for _ in range(width):
            value = (value << 1) | ((data[cursor // 8] >> (7 - cursor % 8)) & 1)
            cursor += 1
        yield value


def _ue4m3(byte):
    assert 0 <= byte < 127
    exponent, mantissa = byte >> 3, byte & 7
    return mantissa * 2.0 ** -9 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)


def decode_window_bytes(blob):
    """Reconstruct this transform-free paired LUT wire from serialized bytes."""
    artifact = parse(blob)
    manifest = artifact.manifest
    assert (manifest.body, manifest.span, manifest.scale_plane.kind) == (
        BodyKind.WINDOW, 1, ScalePlaneKind.LUT)
    rows, cols = manifest.geometry.rows, manifest.geometry.columns
    half = manifest.geometry.half_weights
    chunks = {d.kind: artifact.plane_region[offset:offset + content]
              for d, offset, content, _total in plane_ranges(manifest, artifact.terminal)}
    steps = rows // 2
    initial = [0] * cols
    if manifest.shard is not None and manifest.shard.has_initial_state:
        initial = list(_fields(chunks[PlaneKind.INITIAL_STATE],
                               [manifest.shard.state_bits] * cols))
    fields = iter(_fields(chunks[PlaneKind.BODY],
                          [rate for rate in manifest.rates for _ in range(steps)]))
    nibbles = list(_fields(chunks[PlaneKind.SCALE_REFINE], [4] * (rows * cols // half)))
    table = chunks[PlaneKind.ALPHABET]
    assert len(table) == 1 << manifest.window_bits
    lut = [_ue4m3(byte) for byte in manifest.scale_plane.table]
    # Hardware E2M1 magnitude codes, with bit 3 the sign (including -0).
    magnitudes = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    scales = torch.tensor([lut[index] for index in nibbles], dtype=torch.float32)
    scales = scales.reshape(rows, cols // half) * float(manifest.scale_plane.global_scale)
    out = torch.empty(rows, cols, dtype=torch.float32)
    mask = (1 << manifest.window_bits) - 1
    for column, rate in enumerate(manifest.rates):
        state = initial[column]
        for step in range(steps):
            state = ((state << rate) | next(fields)) & mask
            code = table[state]
            for member, nibble in enumerate((code >> 4, code & 15)):
                value = -magnitudes[nibble & 7] if nibble & 8 else magnitudes[nibble]
                row = 2 * step + member
                out[row, column] = value * scales[row, column // half]
    return out
