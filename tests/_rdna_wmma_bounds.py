"""Use the native gfx1151 WMMA oracle in Python device tests."""
import atexit
import ctypes
from functools import cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


@cache
def _oracle():
    root = Path(__file__).resolve().parents[1]
    header = root / "tests/csrc/rdna_wmma_bounds.h"
    source = root / "tests/csrc/rdna_wmma_bounds.cpp"
    directory = TemporaryDirectory(prefix="rdna-wmma-")
    binary = Path(directory.name) / "bounds.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                    "-I", header.parent, source, "-o", binary], check=True)
    bounds = ctypes.CDLL(str(binary)).rdna_wmma_bounds
    bounds.restype = None
    bounds.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5
    atexit.register(directory.cleanup)
    return bounds


def negative_zero_mask(a, b):
    """Mark each matrix product that contains a negative-zero term."""
    left, right = a.unsqueeze(-1), b.unsqueeze(-3)
    return (((left == 0) | (right == 0)) & (left.signbit() != right.signbit())).any(-2)


def wmma_bounds(arch, dot, mass, negative_zero, k, splits=1):
    if arch != "gfx1151":
        return dot, dot

    import torch

    assert dot.shape == mass.shape == negative_zero.shape
    assert dot.dtype == mass.dtype == torch.float32 and negative_zero.dtype == torch.bool
    tensors = [tensor.cpu().resolve_neg().contiguous() for tensor in (dot, mass, negative_zero)]
    low, high = torch.empty_like(tensors[0]), torch.empty_like(tensors[0])
    _oracle()(dot.numel(), k, splits, *(tensor.data_ptr() for tensor in (*tensors, low, high)))
    return low.to(dot.device), high.to(dot.device)
