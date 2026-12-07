"""``mlx.nn`` modules over the Tessera Metal planes (unattested, tessera#2567).

The swap contract ``metal_serve`` calls by name: ``upload_tables(bank)``,
``TesseraMetalLinear(planes | MetalFusedUnit | sequence of planes, tables)``,
``TesseraMetalSwitchGLU(stack, tables)`` and ``TesseraMetalEmbedding(vocab, tables)``.

Every plane is held in a frozen dataclass (or a tuple of them) under an ``_``-prefixed attribute.
MLX walks a module's ``dict``, ``list`` and ``Module`` values, ``_``-prefixed or not, in
``children()`` and ``leaf_modules()``; it never walks a tuple or a plain object.  So ``parameters()``
and ``children()`` are empty and ``load_weights(..., strict=True)`` expects no tensor: the wire is
loaded through ``metal_planes``, never as weights.  ``calls`` (and ``linear_calls`` for
``as_linear``) count the dispatches, so a served-KL run can show that every swapped module ran.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from . import metal_ops as mo
from .metal_planes import MetalFusedUnit, MetalPlanes, MetalRoutedStack, MetalTiedVocab

upload_tables = mo.upload_metal_table_bank


class TesseraMetalLinear(nn.Module):
    """``x @ W.T`` with no bias.  A fused unit or a sequence of member planes is one weight whose
    members' rows are stacked in order: their outputs concatenate along the last axis."""

    def __init__(self, planes: "MetalPlanes | MetalFusedUnit | tuple | list", tables: mo.MetalTables):
        super().__init__()
        if isinstance(planes, MetalFusedUnit):
            planes = tuple(member for _, member in planes.roles)
        members = tuple(planes) if isinstance(planes, (tuple, list)) else (planes,)
        self._units = tuple(mo.upload_metal_planes(p, tables) for p in members)
        self.calls = 0

    def __call__(self, x: mx.array) -> mx.array:
        self.calls += 1
        ys = [mo.metal_dense(unit, x) for unit in self._units]
        return ys[0] if len(ys) == 1 else mx.concatenate(ys, axis=-1)


class TesseraMetalSwitchGLU(nn.Module):
    """The ``mlx_lm`` ``SwitchGLU`` contract: ``(x [..., H], indices [..., k]) -> [..., k, H]``, ``silu(gate) * up``."""

    def __init__(self, stack: MetalRoutedStack, tables: mo.MetalTables):
        super().__init__()
        self._stack = mo.upload_metal_routed_stack(stack, tables)
        self.calls = 0

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        self.calls += 1
        return mo.metal_routed_swiglu(self._stack, x, indices)


class TesseraMetalEmbedding(nn.Module):
    """A tied vocabulary: ``__call__(ids)`` gathers rows and ``as_linear(x)`` is the LM head, on one set of arrays."""

    def __init__(self, vocab: MetalTiedVocab, tables: mo.MetalTables, dtype=mx.bfloat16):
        super().__init__()
        self._unit = mo.upload_metal_planes(vocab.planes, tables)
        mo.require_gather_dtype(self._unit, dtype)
        self._dtype = dtype
        self.calls = self.linear_calls = 0

    def __call__(self, ids: mx.array) -> mx.array:
        self.calls += 1
        rows = mo.metal_gather_rows(self._unit, ids.reshape(-1), out_dtype=self._dtype)
        return rows.reshape(*ids.shape, self._unit.cols)

    def as_linear(self, x: mx.array) -> mx.array:
        self.linear_calls += 1
        return mo.metal_dense(self._unit, x)
