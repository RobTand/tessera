"""Content identities for producer tensors and Hessian captures."""
from functools import lru_cache
import hashlib
import json

ALGORITHM = "sha256.dtype_shape_contiguous.v1"
#: An internal export's identity (tessera#3157): dtype, shape and byte count,
#: no value read. Its own name, so it never compares equal to a sha256 one.
FAST_ALGORITHM = "meta.dtype_shape_nbytes.v1"


def _contiguous_tensor_hasher(dtype, shape):
    header = json.dumps({"dtype": dtype, "shape": shape}, sort_keys=True).encode()
    return hashlib.sha256(header + b"\0")


@lru_cache
def zero_float32_square_digest(columns):
    """Hash a square float32 tensor of positive zeroes in bounded chunks."""
    digest = _contiguous_tensor_hasher("torch.float32", [columns, columns])
    remaining = 4 * columns**2
    zeroes = memoryview(bytes(min(remaining, 64 * 1024)))
    while remaining:
        chunk = zeroes[:remaining]
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def digest_host_tensor(value) -> str:
    """The ``sha256.dtype_shape_contiguous.v1`` digest of a contiguous host tensor.

    The construction ``tensor_identity`` stamps on every cached unit and every
    sealed capture, in one place: dtype and shape as JSON, a NUL, then the
    bytes.  ``value`` must already be a contiguous CPU tensor -- a pinned
    staging buffer the seal prefetch filled counts, which is why this is
    split out -- and the bytes are fed to the hash through the buffer
    protocol rather than ``tobytes()``: the digest is the same, the 64 MiB
    copy under the GIL is not made.
    """
    import torch

    if value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError("digest_host_tensor needs a contiguous CPU tensor")
    digest = _contiguous_tensor_hasher(str(value.dtype), list(value.shape))
    digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def host_fingerprint(value) -> int:
    """An exact, order-free integer over a contiguous host tensor's bytes.

    The sum of the bytes read as int32 words (int64 accumulator, so it is
    exact and independent of reduction order), or of the raw bytes when the
    length is not a whole number of words.  ``activation_source.device_fingerprint``
    computes the same integer from a device tensor without staging it: the
    seal prefetch takes this one from the bytes it digested, the consumer
    takes that one from the tensor it is about to encode, and they agree
    exactly when the bytes do.  It is a change detector for the seal's memo,
    not a digest -- the digest is the sha256 beside it.
    """
    import numpy as np
    import torch

    if value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError("host_fingerprint needs a contiguous CPU tensor")
    raw = value.view(torch.uint8).numpy()
    if raw.nbytes % 4 == 0:
        return int(raw.view(np.int32).sum(dtype=np.int64))
    return int(raw.sum(dtype=np.int64))


def fast_tensor_identity(tensor) -> dict:
    """The ``FAST_ALGORITHM`` identity: no copy, no hash, no value read."""
    return {"algorithm": FAST_ALGORITHM, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "nbytes": tensor.numel() * tensor.element_size()}


def tensor_identity(tensor) -> dict:
    """Hash actual contiguous values, dtype and shape; never a filename."""
    value = tensor.detach().cpu().contiguous()
    return {"algorithm": ALGORITHM, "dtype": str(value.dtype),
            "shape": list(value.shape), "sha256": digest_host_tensor(value)}
