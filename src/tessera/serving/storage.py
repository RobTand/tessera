"""Measure the unique allocations that back a set of tensor views."""
from __future__ import annotations

import hashlib
from typing import Iterable

import torch


def resident_storage_bytes(tensors: Iterable[tuple[str, torch.Tensor]]) -> int:
    """Backing bytes held by declared views, charging each allocation once.

    A slice keeps its whole allocation alive. Neither a tensor's logical
    shape nor the number of aliases changes that charge. This is ownership
    accounting, not an allocator-reserved or process-wide memory reading;
    references held outside this declaration still keep their storage alive.
    """
    return sum(size for _, _, size in storage_allocations(tensors))


def storage_allocations(tensors):
    allocations = set()
    for name, tensor in tensors:
        if tensor.device.type == "meta":
            raise TypeError(f"{name}: a meta tensor has no resident backing storage")
        storage = tensor.untyped_storage()
        allocations.add((str(tensor.device), storage.data_ptr(), storage.nbytes()))
    return tuple(sorted(allocations))


def storage_identity(tensors):
    return hashlib.sha256(repr(storage_allocations(tensors)).encode()).hexdigest()
