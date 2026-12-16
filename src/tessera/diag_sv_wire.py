"""Read or replace FP16 row factors without expanding a unit's packed weights."""

from dataclasses import replace
import hashlib
import struct
import sys

import torch

from .container import parse, parse_head, plane_ranges, serialize
from .diagonals import Diagonals, require_invertible_diagonals
from .errors import GrammarError, SchemaError
from .fused_frame import FUSED_MAGIC
from .manifest import ScalePlaneKind, check_scale_plane_shape
from .mcw1_wire import MCW1_MAGIC
from .planes import PlaneKind

__all__ = ["read_wire_diag_sv", "rewrite_wire_diag_sv"]


def _inspect_single_unit(data):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("expected bytes, bytearray or memoryview for a Tessera unit")
    raw = data if type(data) is bytes else bytes(data)
    if raw.startswith(MCW1_MAGIC):
        raise ValueError("MCW1 blobs do not carry a Tessera DIAG_SV plane; skip MCW1 units")
    if raw.startswith(FUSED_MAGIC):
        raise ValueError("fused TSRFUSE1 containers hold multiple members; use "
                         "tessera.fused_frame.parse_fused and pack_fused. Pass each member.blob separately")

    head = parse_head(raw)
    art = parse(raw)
    manifest, terminal = art.manifest, art.terminal
    if terminal.exact_bytes != max(t.exact_bytes for t in manifest.terminals):
        raise ValueError("cannot inspect or rewrite DIAG_SV on a truncated Tessera artifact")
    if head.region_bytes != terminal.exact_bytes:
        raise SchemaError("header plane-region length differs from the full terminal")
    if manifest.shard is not None:
        raise ValueError("cannot inspect or rewrite DIAG_SV on a sharded Tessera artifact")

    counts = dict(zip(manifest.plane_order, terminal.plane_elements))
    sizes = {PlaneKind.DIAG_SV: manifest.geometry.rows, PlaneKind.DIAG_SU: manifest.geometry.columns}
    spans = {}
    for desc, offset, content, total in plane_ranges(manifest, terminal):
        if desc.kind not in sizes:
            continue
        count = desc.element_count
        if (count not in (0, sizes[desc.kind]) or counts[desc.kind] != count
                or content != total or total != 2 * count):
            raise SchemaError(f"{desc.kind.name} must be empty or hold {sizes[desc.kind]} unpadded FP16 words")
        if count:
            spans[desc.kind] = slice(offset, offset + total)

    sv, su = spans.get(PlaneKind.DIAG_SV), spans.get(PlaneKind.DIAG_SU)
    kind = manifest.scale_plane.kind
    if kind in (ScalePlaneKind.S6B, ScalePlaneKind.LUT):
        if (sv is None) != (su is None):
            raise SchemaError(f"{kind.name} requires DIAG_SV and DIAG_SU together")
    elif kind not in (ScalePlaneKind.CHANNEL, ScalePlaneKind.MX):
        raise SchemaError(f"unknown scale plane {kind!r}")
    try:
        check_scale_plane_shape(kind, counts.__getitem__, manifest.geometry)
    except GrammarError as exc:
        raise SchemaError(f"invalid DIAG_SV layout: {exc}") from exc
    return raw, head.schema_minor, art, sv, art.plane_region[su] if su else b""


def _bytes_to_fp16(raw_sv: bytes, count: int) -> torch.Tensor:
    if sys.byteorder == "big":
        raw_sv = struct.pack(f"={count}H", *struct.unpack(f"<{count}H", raw_sv))
    return torch.frombuffer(bytearray(raw_sv), dtype=torch.float16, count=count)


def _validate(sv, su_bytes):
    # CHANNEL has zero input factors. Its row words obey the same FP16 rule.
    su = _bytes_to_fp16(su_bytes, len(su_bytes) // 2) if su_bytes else sv.new_empty(0)
    try:
        require_invertible_diagonals(Diagonals(sv=sv, su=su))
    except GrammarError as exc:
        raise ValueError(str(exc)) from exc


def _fp16_to_bytes(sv: torch.Tensor, rows: int, su_bytes: bytes) -> bytes:
    if not isinstance(sv, torch.Tensor):
        raise TypeError("DIAG_SV requires a torch.Tensor")
    if sv.shape != (rows,) or sv.dtype is not torch.float16:
        raise ValueError(f"DIAG_SV requires shape ({rows},) and dtype torch.float16, got {sv.shape} and {sv.dtype}")
    cpu = sv.detach().resolve_neg().to(device="cpu").contiguous().clone()
    _validate(cpu, su_bytes)
    buf = bytearray(2 * rows)
    torch.frombuffer(buf, dtype=torch.float16).copy_(cpu)
    if sys.byteorder == "big":
        return struct.pack(f"<{rows}H", *struct.unpack(f"={rows}H", buf))
    return bytes(buf)


def read_wire_diag_sv(data: bytes | bytearray | memoryview) -> torch.Tensor | None:
    """Return a writable CPU copy of the row words, or None if the plane is absent."""
    _, _, art, span, su = _inspect_single_unit(data)
    if span is None:
        return None
    sv = _bytes_to_fp16(art.plane_region[span], art.manifest.geometry.rows)
    _validate(sv, su)
    return sv


def rewrite_wire_diag_sv(data: bytes | bytearray | memoryview, new_sv: torch.Tensor) -> bytes:
    """Replace an existing DIAG_SV plane at its original offset and byte length."""
    raw, minor, art, span, su = _inspect_single_unit(data)
    manifest = art.manifest
    if span is None:
        raise ValueError(f"{manifest.scale_plane.kind.name} Tessera artifact carries no DIAG_SV plane")
    words = _fp16_to_bytes(new_sv, manifest.geometry.rows, su)
    if words == art.plane_region[span]:
        return raw
    if (manifest.scale_plane.kind is ScalePlaneKind.CHANNEL
            and art.terminal.plane_elements[manifest.plane_order.index(PlaneKind.RELEASE)] > 0):
        raise ValueError("RELEASE ranks values scaled by CHANNEL DIAG_SV. "
                         "Changing DIAG_SV can move the override indices.")
    if minor != manifest.schema_minor:
        raise SchemaError(f"cannot rewrite DIAG_SV in place on non-canonical schema minor {minor} "
                          f"(expected {manifest.schema_minor})")

    region = bytearray(art.plane_region)
    region[span] = words
    view = memoryview(region)
    whole = hashlib.sha256(view).digest()
    digest = hashlib.sha256(words).digest()
    planes = tuple(replace(p, content_digest=digest) if p.kind is PlaneKind.DIAG_SV else p
                   for p in manifest.planes)
    terminals = tuple(replace(t, payload_digest=whole if t.exact_bytes == len(region)
                              else hashlib.sha256(view[:t.exact_bytes]).digest()) for t in manifest.terminals)
    updated = replace(manifest, planes=planes, terminals=terminals, payload_digest=whole)
    out = serialize(updated, bytes(region), verify_digests=False)
    if len(out) != len(raw):
        raise SchemaError(f"DIAG_SV rewrite changed the artifact length from {len(raw)} to {len(out)} bytes")
    return out
