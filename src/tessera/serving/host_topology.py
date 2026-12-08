"""Platform-agnostic, fail-closed host/device memory topology detection.

Distinguishes discrete GPUs capable of UVA mapped pinned-host memory (e.g.,
desktop/server NVIDIA CUDA or AMD ROCm cards) from unified-memory architectures
(DGX Spark GB10, AMD Strix Halo APUs, Apple Silicon MPS) where spilling weights
from GPU to host frees 0 B and doubles memory pressure.

Every ambiguous, unavailable, or failing probe fails closed to
``discrete_mapped_host = False``.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import mmap
import sys
from typing import Any, Callable

__all__ = [
    "HOST_REGISTER_PORTABLE",
    "HOST_REGISTER_MAPPED",
    "HOST_REGISTER_PORTABLE_MAPPED",
    "HostMemoryTopology",
    "detect_host_topology",
    "discrete_mapped_host_capable",
    "resolve_mapped_device_pointer",
    "reset_topology_cache_for_tests",
]

#: Shared flag bits in both CUDA (driver_types.h) and ROCm HIP (hip_runtime_api.h).
HOST_REGISTER_PORTABLE = 0x01
HOST_REGISTER_MAPPED = 0x02
HOST_REGISTER_PORTABLE_MAPPED = HOST_REGISTER_PORTABLE | HOST_REGISTER_MAPPED


@dataclass(frozen=True)
class HostMemoryTopology:
    """Observed host/device memory topology for one device."""

    device: str
    backend: str
    is_integrated: bool | None
    can_map_host_memory: bool | None
    discrete_mapped_host: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "backend": self.backend,
            "is_integrated": self.is_integrated,
            "can_map_host_memory": self.can_map_host_memory,
            "discrete_mapped_host": self.discrete_mapped_host,
            "reason": self.reason,
        }


_TOPOLOGY_CACHE: dict[str, HostMemoryTopology] = {}


def reset_topology_cache_for_tests() -> None:
    """Clear cached device topology readings (tests only)."""
    _TOPOLOGY_CACHE.clear()


def _parse_device(device: Any, torch_module: Any) -> tuple[str, int | None, str]:
    if device is None:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None and cuda.is_available():
            idx = int(cuda.current_device())
            return "cuda", idx, f"cuda:{idx}"
        return "cpu", None, "cpu"
    if isinstance(device, int):
        return "cuda", device, f"cuda:{device}"
    dev = torch_module.device(device) if hasattr(torch_module, "device") else None
    if dev is not None:
        dtype = str(dev.type)
        idx = dev.index
        if dtype == "cuda" and idx is None:
            cuda = getattr(torch_module, "cuda", None)
            idx = int(cuda.current_device()) if (cuda is not None and cuda.is_available()) else 0
        label = f"{dtype}:{idx}" if idx is not None else dtype
        return dtype, idx, label
    text = str(device)
    if ":" in text:
        head, tail = text.split(":", 1)
        return head, int(tail), text
    return text, None, text


def resolve_mapped_device_pointer(host_ptr: int, backend: str) -> int:
    """Resolve the GPU-accessible device pointer for a mapped pinned host buffer.

    Prefers the live runtime's ``cudaHostGetDevicePointer`` /
    ``hipHostGetDevicePointer`` symbol when exported in the process namespace
    (``CDLL(None)``, which maps no new shared library). When PyTorch loads its
    runtime ``RTLD_LOCAL`` so that symbol is hidden, 64-bit UVA / HSA flat
    virtual addressing guarantees ``dev_ptr == host_ptr`` after a successful
    ``cudaHostRegister(..., Portable|Mapped)`` call.
    """
    if host_ptr <= 0:
        raise RuntimeError(f"invalid host pointer {host_ptr!r} for mapped host buffer")
    symbol = "hipHostGetDevicePointer" if backend == "hip" else "cudaHostGetDevicePointer"
    try:
        proc = ctypes.CDLL(None)
        fn = getattr(proc, symbol, None)
    except OSError:
        fn = None
    if fn is not None:
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        dev_ptr = ctypes.c_void_p(0)
        rc = int(fn(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), ctypes.c_uint(0)))
        if rc != 0 or not dev_ptr.value:
            raise RuntimeError(
                f"{symbol} failed (rc={rc}, dev_ptr={dev_ptr.value}); refusing unverified host mapping"
            )
        return int(dev_ptr.value)
    if sys.maxsize <= 2**32:
        raise RuntimeError(
            f"{symbol} is unavailable on a 32-bit process; cannot assume UVA pointer identity"
        )
    return int(host_ptr)


def _probe_mapped_host_memory(backend: str, device_index: int, cudart: Any) -> tuple[bool, str]:
    """Verify live mapped pinned-host registration on a 1-page anonymous buffer."""
    del device_index
    if cudart is None:
        return False, "torch.cuda.cudart() is unavailable"
    register = getattr(cudart, "cudaHostRegister", None)
    unregister = getattr(cudart, "cudaHostUnregister", None)
    if register is None or unregister is None:
        return False, "cudart lacks cudaHostRegister/cudaHostUnregister"
    page_size = mmap.PAGESIZE
    mm = mmap.mmap(-1, page_size)
    registered = False
    try:
        buf = ctypes.c_char.from_buffer(mm)
        addr = ctypes.addressof(buf)
        rc = int(register(addr, page_size, HOST_REGISTER_PORTABLE_MAPPED))
        if rc != 0:
            return False, f"cudaHostRegister(Portable|Mapped) failed with runtime error {rc}"
        registered = True
        dev_ptr = resolve_mapped_device_pointer(addr, backend)
        if not dev_ptr:
            return False, "resolved mapped device pointer is NULL"
        return True, "verified discrete GPU with mapped pinned-host memory"
    except Exception as exc:  # noqa: BLE001 -- fail closed on any probe error
        return False, f"mapped pinned-host probe failed: {exc}"
    finally:
        if registered:
            try:
                unregister(addr)
            except Exception:  # noqa: BLE001
                pass
        try:
            del buf
        except UnboundLocalError:
            pass
        mm.close()


def detect_host_topology(
    device: Any = None,
    *,
    torch_module: Any = None,
    map_probe: Callable[[str, int, Any], tuple[bool, str]] | None = None,
) -> HostMemoryTopology:
    """Detect whether ``device`` is a verified discrete GPU supporting mapped host memory.

    Fail-closed contract:
    - Apple Silicon MPS, integrated/UMA GPUs (``is_integrated != 0``, including
      DGX Spark GB10 and AMD Strix Halo), CPUs, missing attributes, unavailable
      runtimes, and failed probes all return ``discrete_mapped_host=False``.
    - Only when ``is_integrated == 0`` AND mapped pinned-host registration
      succeeds does this return ``discrete_mapped_host=True``.
    """
    use_cache = torch_module is None and map_probe is None
    if torch_module is None:
        import torch as torch_module

    try:
        dev_type, dev_index, dev_label = _parse_device(device, torch_module)
    except Exception as exc:  # noqa: BLE001
        return HostMemoryTopology(
            device=str(device), backend="unknown", is_integrated=None,
            can_map_host_memory=False, discrete_mapped_host=False,
            reason=f"could not parse device {device!r}: {exc}",
        )

    if use_cache and dev_label in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[dev_label]

    def _finish(result: HostMemoryTopology) -> HostMemoryTopology:
        if use_cache:
            _TOPOLOGY_CACHE[dev_label] = result
        return result

    if dev_type == "mps":
        return _finish(HostMemoryTopology(
            device=dev_label, backend="mps", is_integrated=True,
            can_map_host_memory=False, discrete_mapped_host=False,
            reason="Apple Silicon MPS uses unified memory; host spill frees 0 B",
        ))
    if dev_type != "cuda":
        return _finish(HostMemoryTopology(
            device=dev_label, backend=dev_type, is_integrated=None,
            can_map_host_memory=False, discrete_mapped_host=False,
            reason=f"device type {dev_type!r} is not a discrete GPU",
        ))

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        return _finish(HostMemoryTopology(
            device=dev_label, backend="cuda", is_integrated=None,
            can_map_host_memory=False, discrete_mapped_host=False,
            reason="CUDA/ROCm runtime is unavailable",
        ))

    backend_name = "hip" if getattr(getattr(torch_module, "version", None), "hip", None) else "cuda"
    idx = 0 if dev_index is None else int(dev_index)
    try:
        props = cuda.get_device_properties(idx)
    except Exception as exc:  # noqa: BLE001
        return _finish(HostMemoryTopology(
            device=dev_label, backend=backend_name, is_integrated=None,
            can_map_host_memory=False, discrete_mapped_host=False,
            reason=f"device property probe failed: {exc}",
        ))

    raw_integrated = getattr(props, "is_integrated", None)
    if raw_integrated is None:
        return _finish(HostMemoryTopology(
            device=dev_label, backend=backend_name, is_integrated=None,
            can_map_host_memory=False, discrete_mapped_host=False,
            reason="device properties do not report is_integrated; failing closed",
        ))

    if bool(raw_integrated):
        return _finish(HostMemoryTopology(
            device=dev_label, backend=backend_name, is_integrated=True,
            can_map_host_memory=None, discrete_mapped_host=False,
            reason="unified memory GPU (is_integrated=1): host spill frees 0 B",
        ))

    probe = _probe_mapped_host_memory if map_probe is None else map_probe
    try:
        cudart = cuda.cudart() if hasattr(cuda, "cudart") else None
        can_map, reason = probe(backend_name, idx, cudart)
    except Exception as exc:  # noqa: BLE001
        can_map, reason = False, f"mapped pinned-host probe raised: {exc}"

    return _finish(HostMemoryTopology(
        device=dev_label,
        backend=backend_name,
        is_integrated=False,
        can_map_host_memory=bool(can_map),
        discrete_mapped_host=bool(can_map),
        reason=reason,
    ))


def discrete_mapped_host_capable(
    device: Any = None,
    *,
    torch_module: Any = None,
    map_probe: Callable[[str, int, Any], tuple[bool, str]] | None = None,
) -> bool:
    """True iff ``device`` is a verified discrete GPU capable of mapped host memory."""
    return detect_host_topology(
        device, torch_module=torch_module, map_probe=map_probe,
    ).discrete_mapped_host
