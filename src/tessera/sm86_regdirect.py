"""Ampere FP16 MMA over the T-8 fragment wire. Preparation owns all index planes."""
from __future__ import annotations

from copyreg import _slotnames
import ctypes
from dataclasses import dataclass, field
from functools import lru_cache
import math
import operator
from pathlib import Path
from threading import Lock

import torch

from .lazy_neg import resolve_neg
from .regdirect_routed import GROUPS, TABLES, TILE, KSTEP, SUPPORTED_RATES as SM86_RATES, validate_kperm, validate_rate_offsets
from .serving.backend import backend, ensure_toolchain_on_path, offload_flags, platform_token, probed_platform_token
from .serving.ext import GUARDED_BUILD_SUFFIX, jit_build_directory, refuse_build

_WEIGHT = ("wire", "expert_word0", "hist", "expert_hist0", "rate", "kperm", "table", "wscale")


def _plane(name, tensor, dtype, shape, alignment=1, device=None):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise ValueError(f"{name} needs dtype {dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} needs shape {shape}, got {tuple(tensor.shape)}")
    alignment = max(alignment, tensor.element_size())
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} needs {alignment}-byte alignment")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}")


@dataclass(frozen=True)
class Weights:
    mode: int
    ks: int
    _planes: tuple
    _extended: bool

    @property
    def device(self):
        return self._planes[0].device

    @property
    def shape(self):
        return self._planes[-1].shape


def prepare(*, mode, ks, wire, expert_word0, hist, expert_hist0, rate, kperm, table, wscale, device=None):
    """Validate and copy a regdirect_routed.fragment_stack to the destination device."""
    ks = operator.index(ks)
    if mode not in GROUPS or not 0 < ks <= 32768 // GROUPS[mode]:
        raise ValueError(f"unsupported mode {mode} or ks {ks}")
    if wscale.ndim != 3:
        raise ValueError("wscale needs shape [experts, projections, rows]")
    e, p, rows = wscale.shape
    if not 0 < e <= 2**31 - 1 or not 0 < rows <= 2**31 - TILE or p != TABLES[mode]:
        raise ValueError("wscale has unsupported experts, projections or rows")
    groups = ks * GROUPS[mode]
    _plane("rate", rate, torch.int32, (e,))
    _plane("expert_word0", expert_word0, torch.int64, (e,))
    _plane("expert_hist0", expert_hist0, torch.int64, (e,))
    validate_kperm(kperm, experts=e, groups=groups, error_cls=ValueError)
    _plane("table", table, torch.uint8, (e, p, 16384), 16)
    _plane("wscale", wscale, torch.float32, (e, p, rows))
    profiles = rate.cpu()
    wo, ho = validate_rate_offsets(
        profiles, expert_word0, expert_hist0,
        rows=rows, ks=ks,
        supported_rates=SM86_RATES, error_cls=ValueError,
    )
    _plane("wire", wire, torch.int32, (wo,))
    _plane("hist", hist, torch.int32, (ho,))
    device = wire.device if device is None else torch.device(device)
    tensors = wire, expert_word0, hist, expert_hist0, rate, kperm, table, wscale
    extended = any((v >> 8 > 0 and (v & 15) not in (3, 4)) or
                   (v >> 8 < ks and (v >> 4 & 15) not in (3, 4)) for v in profiles.tolist())
    return Weights(mode, ks, tuple(t.detach().to(device=device, copy=True) for t in tensors), extended)


def resident_bytes(weight):
    """Bytes in the eight owned weight allocations, including row scales and history."""
    return sum(t.nbytes for t in weight._planes)


def _route_tile(routes, experts, paired):
    columns = 4 if paired else 8
    rt = min(4, 1 << ((routes - 1) // (columns * experts)).bit_length())
    return rt, columns * rt


def _full_down_candidate(routes, splits):
    return routes >= 64 and splits in (None, 1)


def geometry(*, routes, experts, rows, ks, sms, splits=None, blocks_per_sm=1, items=None,
             dense_down_blocks_per_sm=0, paired=False):
    """Return route tiles and K parts. An optional dense FP16 down capacity admits one full-K wave."""
    if min(routes, experts, rows, ks, sms) < 1:
        raise ValueError("geometry needs positive routes, experts, rows, ks and sms")
    rt, sb = _route_tile(routes, experts, paired)
    if items is None:
        items = max(min(experts, routes), (routes + sb - 1) // sb)
    tiles = (rows + TILE - 1) // TILE
    tasks = items * tiles
    if not paired and dense_down_blocks_per_sm and experts == 1 and _full_down_candidate(routes, splits):
        full_tasks = ((routes + 63) // 64) * tiles
        if tasks > sms * blocks_per_sm and sms <= full_tasks <= sms * dense_down_blocks_per_sm:
            return 8, 1
    if splits is None:
        splits = max(1, min(ks, sms * blocks_per_sm // tasks))
    splits = operator.index(splits)
    if not 1 <= splits <= ks:
        raise ValueError(f"splits must be in [1,{ks}]")
    return rt, splits


@dataclass(frozen=True)
class Routing:
    experts: int
    tokens: int
    top_k: int
    _sorted: torch.Tensor
    _items: torch.Tensor
    _spans: tuple
    _device_plan: bool = False
    _paired: torch.Tensor | None = field(default=None, init=False, compare=False, repr=False)
    _paired_lock: object = field(default_factory=Lock, init=False, compare=False, repr=False)

    def __getstate__(self):
        state = vars(self).copy()
        state.pop("_paired_lock", None)
        slots = {}
        for name in _slotnames(type(self)):
            if name != "_paired_lock":
                try:
                    slots[name] = object.__getattribute__(self, name)
                except AttributeError:
                    pass
        return (state, slots) if slots else state

    def __setstate__(self, state):
        attrs, slots = state if isinstance(state, tuple) else (state, {})
        self.__dict__.update(attrs or {})
        if "_paired_items" in self.__dict__:
            self.__dict__["_paired"] = self.__dict__.pop("_paired_items")
            self.__dict__.setdefault("_spans", ())
        for name, value in slots.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_paired_lock", Lock())

    @property
    def _paired_items(self):
        if self._paired is not None:
            return self._paired
        n = self.tokens * self.top_k
        width = _route_tile(n, self.experts, True)[1]
        if width == _route_tile(n, self.experts, False)[1]:
            return self._items
        device = self._items.device
        if device.type == "cuda":
            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("CUDA graph capture needs paired routes from routes(..., paired=True)")
        with self._paired_lock:
            if self._paired is None:
                object.__setattr__(self, "_paired", _route_items(self._spans, width, device))
            return self._paired


def _route_items(spans, width, device):
    tasks, first = [], 0
    for expert, count in spans:
        end = first + count
        tasks.extend((expert, pos, min(end, pos + width)) for pos in range(first, end, width))
        first = end
    return torch.tensor(tasks, device=device, dtype=torch.int32)


def _cuda_routes(ids, experts, device):
    if ids.device != device:
        raise ValueError("expert_ids must be on the routing device")
    if experts > 512:
        raise ValueError("CUDA routes support at most 512 experts")
    ids = ids.resolve_neg().contiguous()
    tokens, top_k = ids.shape
    n = ids.numel()
    width = _route_tile(n, experts, False)[1]
    paired_width = _route_tile(n, experts, True)[1]

    def items_for(width):
        count = n if n <= experts else experts + (n - experts) // width
        return torch.empty((count + 1, 3), dtype=torch.int32, device=device)

    order = torch.empty(n, dtype=torch.int32, device=device)
    items = items_for(width)
    paired = items if paired_width == width else items_for(paired_width)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        torch.cuda.check_error(_native(device).sm86_routes(
            ids.data_ptr(), ids.dtype == torch.int64, n, experts, order.data_ptr(),
            items.data_ptr(), len(items) - 1, width,
            paired.data_ptr(), len(paired) - 1, paired_width, stream.cuda_stream))
        ids.record_stream(stream)
    routing = Routing(experts, tokens, top_k, order, items, (), True)
    object.__setattr__(routing, "_paired", paired)
    return routing


def routes(expert_ids, experts, *, device, paired=False):
    """Prepare expert-sorted routes. CUDA input can change on each graph replay."""
    if expert_ids.ndim != 2 or expert_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert_ids needs integer shape [tokens, top_k]")
    m, top_k = expert_ids.shape
    experts = operator.index(experts)
    if not 0 < expert_ids.numel() <= 2**31 - 1 or not 0 < top_k <= experts <= 2**31 - 1:
        raise ValueError("invalid route count, expert count or top_k")
    device = torch.device(device)
    if expert_ids.is_cuda:
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return _cuda_routes(expert_ids, experts, device)
    ids = expert_ids.detach().flatten()
    keys, order = ids.sort(stable=True)
    if keys[0] < 0 or keys[-1] >= experts:
        raise ValueError("expert_ids outside expert range")
    active, counts = keys.unique_consecutive(return_counts=True)
    spans = tuple(zip(active.tolist(), counts.tolist()))

    width = _route_tile(ids.numel(), experts, False)[1]
    routing = Routing(experts, m, top_k, order.to(device=device, dtype=torch.int32),
                      _route_items(spans, width, device), spans)
    if paired:
        _ = routing._paired_items
    return routing


_POINTERS = _WEIGHT + ("x", "a_scale", "sorted", "items", "rw", "out", "partial", "dump", "arrivals", "x_lo", "a_scale_lo")
_INTS = ("ks", "rows", "experts", "routes", "top_k", "items_count", "splits", "input_order", "workers")


class _Params(ctypes.Structure):
    _fields_ = ([(s, ctypes.c_void_p) for s in _POINTERS] + [(s, ctypes.c_int) for s in _INTS]
                + [("limit", ctypes.c_float)])


@lru_cache(None)
def _library(token):
    from torch.utils.cpp_extension import _get_build_directory, load

    name = "tessera_sm86_regdirect_" + token
    refuse_build(name)
    ensure_toolchain_on_path(torch)
    build = _get_build_directory(name, False) + GUARDED_BUILD_SUFFIX
    source = Path(__file__).parent / "serving/csrc/sm86_regdirect.cu"
    with jit_build_directory(build) as build:
        so = load(name, [str(source)], build_directory=build, is_python_module=False,
                  extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo", *offload_flags(token)])
    lib = ctypes.CDLL(so)
    launch = lib.sm86_launch
    ptr = ctypes.c_void_p
    launch.argtypes = [ctypes.POINTER(_Params)] + [ctypes.c_int] * 5 + [ptr]
    launch.restype = ctypes.c_int
    lib.sm86_capacity.argtypes = [ctypes.c_int] * 9 + [ctypes.POINTER(ctypes.c_int)]
    lib.sm86_capacity.restype = ctypes.c_int
    lib.sm86_widen_rows.argtypes = [ptr, ptr, ctypes.c_int64, ptr, ctypes.c_int64, ptr]
    lib.sm86_widen_rows.restype = ctypes.c_int
    lib.sm86_routes.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr,
                              ptr, ctypes.c_int, ctypes.c_int, ptr, ctypes.c_int, ctypes.c_int, ptr]
    lib.sm86_routes.restype = ctypes.c_int
    return lib


def _native(device):
    if device.type != "cuda" or backend(torch) != "cuda" or torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("sm86_regdirect needs NVIDIA sm_80+")
    token = probed_platform_token(device, torch)
    if token != platform_token(device, torch):
        raise ValueError("build platform differs from the weight device")
    return _library(token)


@lru_cache(None)
def _capacity(device, mode, rt, fp16, routed=False, extended=False, single_ks=0, splits=1, scaled=False, paired=False,
              *, device_plan=False):
    blocks = ctypes.c_int()
    with torch.cuda.device(device):
        torch.cuda.check_error(_native(device).sm86_capacity(
            mode, rt, fp16, 2 if device_plan else routed, extended, single_ks, splits, scaled, paired,
            ctypes.byref(blocks)))
    return blocks.value


def _widen_rows(x, arrivals=None):
    out = torch.empty_like(x, dtype=torch.float16)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        torch.cuda.check_error(_native(x.device).sm86_widen_rows(
            x.data_ptr(), out.data_ptr(), x.numel() // 8,
            arrivals.data_ptr() if arrivals is not None else 0,
            arrivals.numel() if arrivals is not None else 0, stream.cuda_stream))
        x.record_stream(stream)
    return out


def _launch(weight, tensors, dimensions, limit, rt, fp16, single_ks=0):
    device = weight.device
    args = _Params(*(t.data_ptr() if t is not None else 0 for t in (*weight._planes, *tensors)),
                   *dimensions, limit)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        err = _native(device).sm86_launch(ctypes.byref(args), weight.mode, rt, fp16,
                                          weight._extended, single_ks, stream.cuda_stream)
        torch.cuda.check_error(err)
        for t in (*weight._planes, *tensors):
            if t is not None:
                t.record_stream(stream)


def dump(weight):
    e, p, rows = weight.shape
    k = weight.ks * GROUPS[weight.mode] * KSTEP
    out = torch.empty((e, p, rows, k), device=weight.device, dtype=torch.uint8)
    _launch(weight, (None,) * 7 + (out, None, None, None), (weight.ks, rows, e, 0, 1, e, 1, 0, 0), 0., 1, False)
    return out


def forward(weight, x, *, a_mode, a_scale=None, routing=None, route_weight=None, limit=math.inf,
            splits=None, input_order=None, x_lo=None, a_scale_lo=None):
    """Project activations with one padding row. Gate emits sorted rows. Down emits flat routes.

    E4M3 uses one FP32 scale per input row. Down accepts one optional weight per sorted route.
    Input rows default to token order for gate/up and sorted order for down.
    """
    e, p, rows = weight.shape
    device = weight.device
    k = weight.ks * GROUPS[weight.mode] * KSTEP
    if x.ndim != 2:
        raise ValueError("x needs shape [rows + 1, K]")
    if routing is None:
        if e != 1:
            raise ValueError("multiple experts require routing")
        tokens, top_k = x.size(0) - 1, 1
        sorted_ids = None
    else:
        if routing.experts != e or routing._items.device != device:
            raise ValueError("routing experts or device differ from weights")
        tokens, top_k = routing.tokens, routing.top_k
        sorted_ids = routing._sorted
    n = tokens * top_k
    order = input_order or ("token" if weight.mode == 0 else "sorted")
    if order not in ("token", "sorted", "flat"):
        raise ValueError("input_order must be token, sorted or flat")
    arows = tokens if order == "token" else n
    if not 0 < n <= 2**31 - 1 or a_mode not in ("fp16", "e4m3"):
        raise ValueError("invalid route count or a_mode")
    fp16 = a_mode == "fp16"
    dtype = torch.float16 if fp16 else (torch.float8_e4m3fn if x.dtype == torch.float8_e4m3fn else torch.uint8)
    _plane("x", x, dtype, (arows + 1, k), 16, device)
    if fp16 and a_scale is not None:
        raise ValueError("fp16 takes no a_scale")
    if not fp16:
        _plane("a_scale", a_scale, torch.float32, (arows,), device=device)
    if (x_lo is None) != (a_scale_lo is None):
        raise ValueError("x_lo and a_scale_lo must be supplied together")
    if x_lo is not None:
        if fp16:
            raise ValueError("x_lo requires e4m3")
        _plane("x_lo", x_lo, dtype, x.shape, 16, device)
        _plane("a_scale_lo", a_scale_lo, torch.float32, (arows,), device=device)
    if route_weight is not None:
        if weight.mode != 2:
            raise ValueError("only down takes route_weight")
        _plane("route_weight", route_weight, torch.float32, (n,), device=device)
    if not limit > 0:
        raise ValueError("limit must be positive")
    if device.type != "cuda":
        raise ValueError("sm86_regdirect needs NVIDIA sm_80+")
    paired = x_lo is not None
    rt, width = _route_tile(n, e, paired)
    items = None if routing is None else (routing._paired_items if paired else routing._items)
    # A raw CUDA pointer reads physical storage, including for PyTorch negative views.
    x, a_scale, route_weight, x_lo, a_scale_lo = (
        resolve_neg(t) for t in (x, a_scale, route_weight, x_lo, a_scale_lo))
    widen = routing is None and weight.mode == 0 and rt == 4 and not fp16 and not paired
    fp16 = fp16 or widen
    count = len(items) if items is not None else (n + width - 1) // width
    plan = routing is not None and routing._device_plan
    count -= plan
    auto = plan and splits is None
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    single_ks = weight.ks if routing is not None and not plan and weight.mode == 0 and fp16 and n == count else 0
    capacity = _capacity(device, weight.mode, rt, fp16, routing is not None, weight._extended, single_ks,
                         paired=paired, device_plan=plan)
    if single_ks and not capacity:
        single_ks = 0
        capacity = _capacity(device, weight.mode, rt, fp16, True, weight._extended)
    full_capacity = 0
    if routing is None and weight.mode == 2 and fp16 and _full_down_candidate(n, splits):
        full_capacity = _capacity(device, weight.mode, 8, True, extended=weight._extended)
    # Every item contains at most width routes. This bounds graph scratch for any replay.
    min_items = (n + width - 1) // width if auto else count
    rt, splits = geometry(routes=n, experts=e, rows=rows, ks=weight.ks, items=min_items, splits=splits,
                          sms=sms, blocks_per_sm=capacity, dense_down_blocks_per_sm=full_capacity, paired=paired)
    if rt == 8:
        count, capacity = (n + 63) // 64, full_capacity
    partial = arrivals = None
    if splits > 1:
        planes = (2 if paired else 1) * p
        partial = torch.empty((splits, planes, n, rows), dtype=torch.float32, device=device)
        counters = count * ((rows + TILE - 1) // TILE)
        arrivals = (torch.empty if widen else torch.zeros)(counters, dtype=torch.int32, device=device)
    if widen:
        x = _widen_rows(x, arrivals)
    out = torch.empty((n, rows), device=device, dtype=torch.bfloat16)
    _launch(weight, (x, a_scale, sorted_ids, items, route_weight, out, partial, None, arrivals, x_lo, a_scale_lo),
            (weight.ks, rows, e, n, top_k, -count if plan else count, -splits if auto else splits,
             ("token", "sorted", "flat").index(order), sms * capacity),
            limit, rt, fp16, single_ks)
    return out
