"""Shared fixtures for resident tensor protocol tests."""
from __future__ import annotations
import dataclasses
import typing
import pytest
torch = pytest.importorskip("torch")
from tessera.routed_fused_e2m1 import DenseE2M1Role


def _e2m1_role(seed):
    hints = typing.get_type_hints(DenseE2M1Role)
    tensors = {field.name: torch.full((4,), float(seed))
               for field in dataclasses.fields(DenseE2M1Role)
               if hints[field.name] is torch.Tensor}
    # A retained slice charges its full backing storage, not its logical size.
    backing = torch.full((16,), float(seed))
    tensors["words"] = backing[:4]
    tensors["plane"] = torch.full((1, 32 * 256 // 32), seed, dtype=torch.uint8)
    role = DenseE2M1Role(rows=32, cols=256, tile_words=1024, slot_words=8, **tensors)
    return role, tensors
