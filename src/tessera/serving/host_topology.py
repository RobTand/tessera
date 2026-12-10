"""Platform-agnostic, fail-closed host/device memory topology detection.

Distinguishes discrete GPUs capable of UVA mapped pinned-host memory (e.g.,
desktop/server NVIDIA CUDA or AMD ROCm cards) from unified-memory architectures
(DGX Spark GB10, AMD Strix Halo APUs, Apple Silicon MPS) where spilling weights
from GPU to host frees 0 B and doubles memory pressure.

Every ambiguous, unavailable, or failing probe fails closed to
``discrete_mapped_host = False``.
"""
from __future__ import annotations

import atexit
import contextlib
import ctypes
from dataclasses import dataclass
import mmap
import sys
from typing import Any, Callable

__all__ = [
    "DL_DEVICE_CPU",
    "DL_DEVICE_CUDA",
    "DL_DEVICE_ROCM",
    "HOST_REGISTER_PORTABLE",
    "HOST_REGISTER_MAPPED",
    "HOST_REGISTER_PORTABLE_MAPPED",
    "HostMemoryTopology",
    "detect_host_topology",
    "discrete_mapped_host_capable",
    "dlpack_tensor_from_ptr",
    "resolve_mapped_device_pointer",
    "require_discrete_mapped_host",
    "reset_topology_cache_for_tests",
]

#: Shared flag bits in both CUDA (driver_types.h) and ROCm HIP (hip_runtime_api.h).
HOST_REGISTER_PORTABLE = 0x01
HOST_REGISTER_MAPPED = 0x02
HOST_REGISTER_PORTABLE_MAPPED = HOST_REGISTER_PORTABLE | HOST_REGISTER_MAPPED

#: DLPack ABI device codes (matches torch/include/ATen/dlpack.h).
DL_DEVICE_CPU = 1
DL_DEVICE_CUDA = 2
DL_DEVICE_ROCM = 10

_DLPACK_DTYPE_BY_NAME: dict[str, tuple[int, int, int]] = {
    "torch.bfloat16": (4, 16, 1),  # kDLBfloat
    "torch.float16": (2, 16, 1),   # kDLFloat
    "torch.float32": (2, 32, 1),   # kDLFloat
}


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_DELETER_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class _DLPackBlock(ctypes.Structure):
    """C-heap-allocated DLManagedTensor + inline shape/strides (safe across Py_FinalizeEx)."""

    _fields_ = [
        ("managed", _DLManagedTensor),
        ("shape", ctypes.c_int64 * 2),
        ("strides", ctypes.c_int64 * 2),
    ]


_PY_CAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PY_CAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PY_CAPSULE_NEW.restype = ctypes.py_object

_PROC_LIBC = ctypes.CDLL(None)
_LIBC_CALLOC = _PROC_LIBC.calloc
_LIBC_CALLOC.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
_LIBC_CALLOC.restype = ctypes.c_void_p
_LIBC_FREE = _PROC_LIBC.free
_LIBC_FREE.argtypes = [ctypes.c_void_p]
_LIBC_FREE.restype = None
_LIBC_FREE_ADDR = ctypes.cast(_LIBC_FREE, ctypes.c_void_p).value

#: Live DLPack allocations indexed by C-heap ``_DLPackBlock`` address.
_LIVE_DL_CAPSULES: dict[int, Any] = {}


def _on_dlpack_delete(ptr: int) -> None:
    if not sys.is_finalizing():
        _LIVE_DL_CAPSULES.pop(ptr, None)
    _LIBC_FREE(ptr)


#: Immortal module-level callback so popping ``_LIVE_DL_CAPSULES[ptr]`` never frees an active trampoline.
_DLPACK_DELETER = _DELETER_FUNC(_on_dlpack_delete)
_DLPACK_DELETER_ADDR = ctypes.cast(_DLPACK_DELETER, ctypes.c_void_p).value


def _disarm_live_dlpack_capsules() -> None:
    """Switch surviving DLPack blocks to pure-C ``free`` before Python tears down libffi closures."""
    for addr in list(_LIVE_DL_CAPSULES):
        block = ctypes.cast(addr, ctypes.POINTER(_DLPackBlock)).contents
        block.managed.deleter = _LIBC_FREE_ADDR
    _LIVE_DL_CAPSULES.clear()


atexit.register(_disarm_live_dlpack_capsules)


def dlpack_tensor_from_ptr(
    data_ptr: int,
    shape: tuple[int, int],
    dtype: Any,
    *,
    device_type: int,
    device_id: int,
    owner: Any,
    torch_module: Any = None,
) -> Any:
    """Wrap a pre-allocated contiguous 2-D pointer as a zero-copy PyTorch tensor via DLPack."""
    spec = _DLPACK_DTYPE_BY_NAME.get(str(dtype))
    if spec is None:
        raise ValueError(f"pinned-host embedding does not support dtype {dtype}")
    if torch_module is None:
        import torch as torch_module
    code, bits, lanes = spec
    rows, cols = int(shape[0]), int(shape[1])

    addr = _LIBC_CALLOC(1, ctypes.sizeof(_DLPackBlock))
    if not addr:
        raise MemoryError("calloc failed for DLManagedTensor")
    block = ctypes.cast(addr, ctypes.POINTER(_DLPackBlock)).contents
    block.shape[0] = rows
    block.shape[1] = cols
    block.strides[0] = cols
    block.strides[1] = 1
    block.managed.dl_tensor = _DLTensor(
        data=ctypes.c_void_p(int(data_ptr)),
        device=_DLDevice(int(device_type), int(device_id)),
        ndim=2,
        dtype=_DLDataType(code, bits, lanes),
        shape=block.shape,
        strides=block.strides,
        byte_offset=0,
    )
    block.managed.manager_ctx = None
    block.managed.deleter = _DLPACK_DELETER_ADDR
    _LIVE_DL_CAPSULES[addr] = owner

    capsule = _PY_CAPSULE_NEW(ctypes.c_void_p(addr), b"dltensor", None)
    try:
        return torch_module.utils.dlpack.from_dlpack(capsule)
    except Exception:
        _LIVE_DL_CAPSULES.pop(addr, None)
        _LIBC_FREE(addr)
        raise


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


def require_discrete_mapped_host(topology: HostMemoryTopology, owner: str) -> None:
    """Refuse host-memory serving for ``owner`` unless ``topology`` is a verified discrete GPU.

    On unified memory a host copy frees 0 B and doubles memory use, so every
    host tier (pinned embedding, PLE gather, Tier 1 pinned host) calls this one
    refusal.
    """
    if not topology.discrete_mapped_host:
        raise ValueError(f"{owner} requires a verified discrete GPU ({topology.reason})")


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
            if cuda is not None and cuda.is_available():
                idx = int(cuda.current_device())
        label = f"{dtype}:{idx}" if idx is not None else dtype
        return dtype, idx, label
    text = str(device)
    if ":" in text:
        head, tail = text.split(":", 1)
        return head, int(tail), text
    return text, None, text


def resolve_mapped_device_pointer(host_ptr: int, backend: str) -> int:
    """Resolve the GPU-accessible device pointer for a mapped pinned host buffer.

    Calls the live runtime's ``cudaHostGetDevicePointer`` /
    ``hipHostGetDevicePointer`` symbol exported in the process namespace
    (``CDLL(None)``, which maps no new shared library). Fails closed if the
    symbol is unavailable, returns a nonzero status, or yields NULL — never
    assumes ``dev_ptr == host_ptr`` without runtime verification.
    """
    if host_ptr <= 0:
        raise RuntimeError(f"invalid host pointer {host_ptr!r} for mapped host buffer")
    symbol = "hipHostGetDevicePointer" if backend == "hip" else "cudaHostGetDevicePointer"
    try:
        proc = ctypes.CDLL(None)
        fn = getattr(proc, symbol, None)
    except OSError:
        fn = None
    if fn is None:
        raise RuntimeError(
            f"{symbol} is unavailable in the process runtime; refusing unverified host mapping"
        )
    if hasattr(fn, "argtypes"):
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
    dev_ptr = ctypes.c_void_p(0)
    rc = int(fn(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), ctypes.c_uint(0)))
    if rc != 0 or not dev_ptr.value:
        raise RuntimeError(
            f"{symbol} failed (rc={rc}, dev_ptr={dev_ptr.value}); refusing unverified host mapping"
        )
    return int(dev_ptr.value)


_CANARY_VALUES = (1.5, -2.25, 3.75, -0.5, 4.0, -8.5, 0.25, 6.125)


def _probe_mapped_host_memory(
    backend: str,
    device_index: int,
    cudart: Any,
    *,
    torch_module: Any = None,
) -> tuple[bool, str]:
    """Verify live mapped pinned-host registration and 1-row device readback on a canary page."""
    if cudart is None:
        return False, "torch.cuda.cudart() is unavailable"
    register = getattr(cudart, "cudaHostRegister", None)
    unregister = getattr(cudart, "cudaHostUnregister", None)
    if register is None or unregister is None:
        return False, "cudart lacks cudaHostRegister/cudaHostUnregister"
    if torch_module is None:
        import torch as torch_module
    cuda = getattr(torch_module, "cuda", None)
    ctx = cuda.device(device_index) if hasattr(cuda, "device") else contextlib.nullcontext()

    page_size = mmap.PAGESIZE
    mm = mmap.mmap(-1, page_size)
    registered = False
    addr = 0
    canary = None
    mapped = None
    probe_id = None
    observed = None
    try:
        canary = torch_module.frombuffer(
            mm, dtype=torch_module.bfloat16, count=len(_CANARY_VALUES),
        ).reshape(1, len(_CANARY_VALUES))
        canary.copy_(torch_module.tensor([_CANARY_VALUES], dtype=torch_module.bfloat16))
        addr = int(canary.data_ptr())
        with ctx:
            rc = int(register(addr, page_size, HOST_REGISTER_PORTABLE_MAPPED))
            if rc != 0:
                return False, f"cudaHostRegister(Portable|Mapped) failed with runtime error {rc}"
            registered = True
            dev_ptr = resolve_mapped_device_pointer(addr, backend)
            dl_dev = DL_DEVICE_ROCM if backend == "hip" else DL_DEVICE_CUDA
            mapped = dlpack_tensor_from_ptr(
                dev_ptr, (1, len(_CANARY_VALUES)), torch_module.bfloat16,
                device_type=dl_dev, device_id=int(device_index), owner=None,
                torch_module=torch_module,
            )
            probe_id = torch_module.zeros((1,), dtype=torch_module.int64, device=f"cuda:{int(device_index)}")
            observed = torch_module.nn.functional.embedding(probe_id, mapped).to("cpu")
            if not torch_module.equal(observed, canary):
                return False, "mapped pinned-host device readback differed from host canary"
        return True, "verified discrete GPU with mapped pinned-host memory"
    except Exception as exc:  # noqa: BLE001 -- fail closed on any probe error
        return False, f"mapped pinned-host probe failed: {exc}"
    finally:
        observed = None
        probe_id = None
        mapped = None
        if registered:
            if hasattr(cuda, "synchronize"):
                try:
                    cuda.synchronize(device_index)
                except Exception:  # noqa: BLE001
                    pass
            try:
                unregister(addr)
            except Exception:  # noqa: BLE001
                pass
        canary = None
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
      runtimes, missing pointer-resolution symbols, and failed canary readbacks
      all return ``discrete_mapped_host=False``.
    - Only when ``is_integrated == 0`` AND mapped pinned-host registration,
      device-pointer resolution, and live 1-row device readback all succeed does
      this return ``discrete_mapped_host=True``.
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
    idx = int(cuda.current_device()) if dev_index is None else int(dev_index)
    dev_label = f"cuda:{idx}"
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

    try:
        cudart = cuda.cudart() if hasattr(cuda, "cudart") else None
        if map_probe is None:
            can_map, reason = _probe_mapped_host_memory(
                backend_name, idx, cudart, torch_module=torch_module,
            )
        else:
            can_map, reason = map_probe(backend_name, idx, cudart)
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
