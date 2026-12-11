"""Price the packed vocabulary rows that one rank reads."""
from __future__ import annotations

from dataclasses import dataclass

from .manifest import BodyKind, ScalePlaneKind
from .shard_geometry import require_no_post_decode_transforms
from .unit_codec import ParsedMetadata


@dataclass(frozen=True)
class EmbeddingLayout:
    meta: ParsedMetadata
    start: int
    stop: int

    def __post_init__(self):
        meta = self.meta
        require_no_post_decode_transforms(release_positions=meta.release_positions,
                                         diagonals=meta.has_diagonals, rotation=meta.rotation)
        if not 0 <= self.start <= self.stop <= meta.rows:
            raise ValueError(f"embedding rows [{self.start}, {self.stop}) outside vocabulary {meta.rows}")
        if meta.body != BodyKind.WINDOW or not 1 <= meta.manifest.window_bits <= 16:
            raise ValueError("embedding requires a WINDOW body with window_bits in 1..16")
        if (meta.grid.name, meta.manifest.scale_plane.kind) not in (
            ("E4M3", ScalePlaneKind.CHANNEL), ("BF16", ScalePlaneKind.CHANNEL),
            ("E2M1x2", ScalePlaneKind.LUT),
        ):
            raise ValueError(f"unsupported embedding grid/plane {meta.grid.name}/{meta.manifest.scale_plane.kind.name}")

    def column_ranges(self):
        """Bit range of the local tuples in each column of the parent BODY."""
        arity = self.meta.grid.arity
        column = 0
        for rate in self.meta.rates:
            yield rate, column + self.start // arity * rate, column + (-(-self.stop // arity)) * rate
            column += self.meta.rows // arity * rate

    def scale_range(self):
        groups = self.meta.columns // self.meta.manifest.geometry.half_weights
        return self.start * groups, self.stop * groups

    def resident_bytes(self):
        if self.start == self.stop:
            return 0
        # Two bytes of history precede the copied bytes in each column.
        body = sum(2 + (end + 7) // 8 - begin // 8 for _, begin, end in self.column_ranges())
        table = 4 * self.meta.grid.arity * (1 << self.meta.manifest.window_bits)
        scales = 4 * (self.stop - self.start)
        if self.meta.manifest.scale_plane.kind == ScalePlaneKind.LUT:
            first, last = self.scale_range()
            groups = self.meta.columns // self.meta.manifest.geometry.half_weights
            scales = ((last + 1) // 2 - first // 2 + 4 * len(self.meta.manifest.scale_plane.table)
                      + 8 * groups)
        return body + table + scales + (8 + 1) * self.meta.columns
