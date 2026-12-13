"""The window body's Viterbi, fused, on the GPU it is meant to run on.

``encode.viterbi_window`` is the definition: an exact Viterbi over ``2^L``
states for a column stream of ``R`` bits per position, one step being a
``[2^R, 2^(L-R)]`` minimum followed by a per-state branch cost.  Written as a
chain of torch ops it is a chain of *materialised* ``[2^L, cols]`` fp32
intermediates -- a view, a min, a repeat_interleave, a subtract, a square, a
sum, an add -- so a step moves eight fronts through memory to do one front's
worth of arithmetic.  That is why the reference reads 96% "utilisation" at a
third of this board's power envelope: it is bandwidth-bound on scratch.

The fused step keeps one minimum and one predecessor per class and column.
One launch carries a batch through every step: a program owns whole
columns, and a block barrier orders its steps, so no step is a launch.  Two
buffers of class minima alternate.  Only the last step writes the full state
costs for the epilogue. A separate kernel traces the winning states through
the stored predecessors.

Finite branch costs and winning path costs are required, even when the caller omits the SSE.

  * ``enable_fp_fusion=False`` on every launch.  Triton contracts ``a*b + c``
    into an FFMA by default -- measured here, 246017 differing results in a
    2^20-element probe -- while the reference, being separate torch kernels,
    never contracts.
  * that flag is *not sufficient* on Blackwell, and the multiply that feeds
    an add is written as inline asm.  See ``_mul``.
  * the class minimum is a scan over the ``2^R`` predecessors with a strict
    ``<``, so the winner is the *first* minimal index.  That is what
    ``torch.min(dim=0)`` returns (verified on this box for CPU and CUDA,
    including the all-``inf`` classes at step 0, where every candidate ties).
    The scan is spelled as a runtime loop rather than a flat unroll
    (``_resolve_scan_unroll``) -- which changes how many loads are in flight and not
    the order of the comparisons.
  * the branch cost is associated exactly as the reference associates it:
    ``(d*d) * w`` per coordinate, then the arity sum, then ``best + branch``.

Torch finds the minimum cost for each column. When the caller requests SSE,
Torch sums each chunk in fp32 and adds the sums in order to a float64 device scalar.
The caller reads the scalar once.
"""
from __future__ import annotations

import collections
import fcntl
import functools
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import weakref

import torch

from .window_cost import (
    WindowCost,
    _front_refusal,
    require_float32_default_dtype,
    require_window_chunk,
    traceback_dtype,
    traceback_row_bytes,
    window_chunk,
    window_chunk_bytes,
)

__all__ = [
    "IndexedWindowTable",
    "fused_available",
    "has_native_cuda_kernel",
    "viterbi_window_fused",
    "window_plan_cache_clear",
]


_INDEXED_TABLE_TOKEN = object()


class IndexedWindowTable:
    """Authoritative 256-entry window table stored as private ``(codes, grid)``.

    Instances are constructed exclusively via :meth:`from_codes`, which clones
    the ``uint8`` codes and 256-entry float32 grid vectors into private storage.
    Neither backing tensor is exposed directly: the CUDA arity-2 kernel reads
    the private pair directly, while reference and Triton paths derive their
    dense ``[2^L, arity]`` view via :meth:`materialize` from the same copies.
    Disagreement between paths is therefore unrepresentable, and no tensor
    ``_version`` counters are read so ``torch.inference_mode()`` works cleanly.
    """

    __slots__ = ("_window_codes", "_grid_vectors")

    def __init__(self, _token, window_codes: torch.Tensor, grid_vectors: torch.Tensor):
        if _token is not _INDEXED_TABLE_TOKEN:
            raise TypeError("construct IndexedWindowTable via IndexedWindowTable.from_codes(...)")
        self._window_codes = window_codes
        self._grid_vectors = grid_vectors

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._window_codes.shape[0]), int(self._grid_vectors.shape[1]))

    def materialize(self, device=None) -> torch.Tensor:
        codes = self._window_codes if device is None else self._window_codes.to(device)
        gvecs = self._grid_vectors if device is None else self._grid_vectors.to(device)
        return gvecs[codes.long()].contiguous()

    def record_stream(self, stream) -> None:
        if self._window_codes.is_cuda:
            self._window_codes.record_stream(stream)
        if self._grid_vectors.is_cuda:
            self._grid_vectors.record_stream(stream)

    @classmethod
    def from_codes(cls, window_codes: torch.Tensor, grid_vectors: torch.Tensor) -> "IndexedWindowTable":
        if window_codes.dtype != torch.uint8 or window_codes.ndim != 1 or window_codes.is_neg():
            raise ValueError(
                f"IndexedWindowTable requires 1-D non-negated uint8 window_codes, got "
                f"{window_codes.dtype} {tuple(window_codes.shape)}")
        if grid_vectors.ndim != 2 or grid_vectors.shape[0] != 256:
            raise ValueError(
                f"IndexedWindowTable requires [256, arity] grid_vectors, got "
                f"{tuple(grid_vectors.shape)}")
        codes = window_codes.detach().clone().contiguous()
        gvecs = (grid_vectors.detach().to(device=codes.device, dtype=torch.float32)
                 .clone().contiguous().resolve_neg())
        return cls(_INDEXED_TABLE_TOKEN, codes, gvecs)


#: Producer-only CUDA C++ fused window Viterbi source (relative to ``tessera``).
_CUDA_SOURCE_REL = "csrc/window_viterbi.cu"
#: The HIP spellings of the CUDA idioms in every producer ``.cu``, beside each
#: of them; a ROCm build force-includes it and a CUDA build never reads it (tessera#481).
_HIP_COMPAT = Path("csrc/hip_compat.cuh")
_CUDA_EXT_LOCK = threading.Lock()
_CUDA_EXT_CACHE: dict[str, tuple[str, object]] = {}


def _cuda_source_path() -> Path:
    return Path(__file__).resolve().parent / _CUDA_SOURCE_REL


#: The ROCm architectures whose fused producer paths ran on a device and matched the
#: reference bit for bit (tessera#481).  gfx1151 compiles clean under
#: ``tests/csrc/check_hip_producer_isa.py``, but no gfx1151 device has run the kernels,
#: so it keeps the reference.
_HIP_QUALIFIED = frozenset({"gfx1201"})
#: Why a device has no producer target, and why the fused paths refuse a device.
_NO_TARGET_REASON = f"no CUDA device, or a HIP device that is not a wave32 {' or '.join(sorted(_HIP_QUALIFIED))}"
_FUSED_UNAVAILABLE_REASON = f"{_NO_TARGET_REASON}, or triton is absent"


def _native_target(device) -> "str | None":
    """The target a producer extension builds for on ``device``, or ``None`` when it has none.

    CUDA: ``sm<major><minor>``.  HIP: the bare ``gcnArchName`` of a wave32
    device in :data:`_HIP_QUALIFIED`, because the kernels index lanes as
    ``tid & 31`` and only those architectures have run against the reference.
    A HIP compute capability is not a target: gfx1200 and gfx1201 both answer ``(12, 0)``.
    """
    if not torch.cuda.is_available():
        return None
    if getattr(torch.version, "hip", None):
        props = torch.cuda.get_device_properties(device)
        arch = props.gcnArchName.split(":", 1)[0]
        return arch if props.warp_size == 32 and arch in _HIP_QUALIFIED else None
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm{major}{minor}"


def _native_flags(target: str, compat: Path) -> "tuple[list[str], list[str]]":
    """``(extra_cflags, extra_cuda_cflags)`` for a producer extension built for ``target``.

    No compiler may contract a multiply into an add.  nvcc keeps
    ``__fmul_rn`` apart by definition and takes ``-fmad=false`` for the rest.
    HIP defines ``__fmul_rn(x, y)`` as ``x * y`` and hipcc contracts by
    default, so the HIP build needs ``-ffp-contract=off``.  hipcc treats a
    separate ``-include`` argument as a source file, so the include is joined.
    """
    if target.startswith("gfx"):
        return ["-O3", "-std=c++20"], ["-O3", "-ffp-contract=off", "-std=c++20", f"--offload-arch={target}",
                                       "-mno-wavefrontsize64", f"-include{compat}"]
    return ["-O3", "-std=c++20"], ["-O3", "-fmad=false", "-std=c++20"]


def _cuda_tool_dirs(compiler: str = "nvcc") -> tuple[str | None, str | None, list[str]]:
    """Locate ``compiler`` (``nvcc`` or ``hipcc``) and ``ninja`` without mutating the process environment."""
    extra: list[str] = []
    ninja = shutil.which("ninja")
    if ninja is None:
        cand = Path(sys.executable).resolve().parent / "ninja"
        if cand.is_file():
            ninja = str(cand)
            extra.append(str(cand.parent))
    found = shutil.which(compiler)
    if found is None:
        homes = (("ROCM_HOME", "ROCM_PATH", "/opt/rocm") if compiler == "hipcc"
                 else ("CUDA_HOME", "CUDA_PATH", "/usr/local/cuda"))
        for base in (*(os.environ.get(name) for name in homes[:2]), homes[2]):
            if not base:
                continue
            cand = Path(base) / "bin" / compiler
            if cand.is_file():
                found = str(cand)
                extra.append(str(cand.parent))
                break
    return found, ninja, extra


_CUDA_PATH_LOCK = threading.Lock()


def _load_cuda_extension(
    src_path: Path,
    name_prefix: str,
    target: str,
    *,
    default_ext_dir: str,
) -> "tuple[str, object]":
    """Build or load one producer extension for ``target`` with serialized environment mutation.

    The build key is the source, ``torch.__version__`` and Python major.minor;
    a HIP build adds :data:`_HIP_COMPAT`.  Torch writes a hipified twin
    beside the ``.cu`` it is handed, so a HIP build copies both files into
    the build directory and compiles them there, and the source tree stays
    clean and may be read-only.  ``PYTORCH_ROCM_ARCH`` is pinned to the
    target for the build: torch adds its own ``--offload-arch`` from it, and
    left unset that is the wheel's whole architecture list.
    """
    if not src_path.is_file():
        return "build_failed", FileNotFoundError(str(src_path))
    hip = target.startswith("gfx")
    compiler, ninja, extra = _cuda_tool_dirs("hipcc" if hip else "nvcc")
    if compiler is None or ninja is None:
        missing = [n for n, p in (("hipcc" if hip else "nvcc", compiler), ("ninja", ninja)) if p is None]
        return "no_toolchain", f"missing {', '.join(missing)}"
    sources = [src_path, src_path.with_name(_HIP_COMPAT.name)] if hip else [src_path]
    with _CUDA_PATH_LOCK:
        saved = {name: os.environ.get(name) for name in ("PATH", "PYTORCH_ROCM_ARCH")}
        try:
            key = hashlib.sha256(b"\0".join(path.read_bytes() for path in sources))
            key.update(f"\0{torch.__version__}\0py{sys.version_info[0]}{sys.version_info[1]}".encode())
            mod_name = f"{name_prefix}_{target}_{key.hexdigest()[:12]}"
            root = Path(os.environ.get("TORCH_EXTENSIONS_DIR")
                        or os.path.expanduser(default_ext_dir))
            build_dir = root / mod_name
            build_dir.mkdir(parents=True, exist_ok=True)
            lock_path = build_dir / ".build.lock"
            if extra:
                existing = saved["PATH"].split(os.pathsep) if saved["PATH"] else []
                add = [d for d in extra if d not in existing]
                if add:
                    os.environ["PATH"] = os.pathsep.join([*add, *existing])
            if hip:
                os.environ["PYTORCH_ROCM_ARCH"] = target
            from torch.utils.cpp_extension import load

            with open(lock_path, "w", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    if hip:
                        for path in sources:
                            shutil.copyfile(path, build_dir / path.name)
                    cflags, cuda_cflags = _native_flags(target, build_dir / _HIP_COMPAT.name)
                    mod = load(
                        name=mod_name,
                        sources=[str(build_dir / src_path.name if hip else src_path)],
                        build_directory=str(build_dir),
                        extra_cflags=cflags,
                        extra_cuda_cflags=cuda_cflags,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            return "loaded", mod
        except Exception as exc:
            return "build_failed", exc
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _cuda_ext_status(device) -> tuple[str, object]:
    """Return ``('loaded', module)``, ``('no_toolchain', reason)``, or ``('build_failed', exc)``."""
    target = _native_target(device)
    if target is None:
        return "no_toolchain", _NO_TARGET_REASON
    cached = _CUDA_EXT_CACHE.get(target)
    if cached is not None:
        return cached
    with _CUDA_EXT_LOCK:
        cached = _CUDA_EXT_CACHE.get(target)
        if cached is not None:
            return cached
        res = _load_cuda_extension(_cuda_source_path(), "tessera_window_viterbi", target,
                                   default_ext_dir="~/tmp/torch-ext-viterbi")
        _CUDA_EXT_CACHE[target] = res
        return res


def _cuda_ext(device):
    """Return the loaded CUDA C++ extension module, or ``None`` if unavailable."""
    status, payload = _cuda_ext_status(device)
    return payload if status == "loaded" else None


#: Full four-column-group multiplier for ``R=4, BC=4`` in ``_cuda_bc``: widen
#: from ``BC=2`` (16 KiB double-buffered, ``MIN_BLOCKS=4``) to ``BC=4`` (32 KiB
#: double-buffered, ``MIN_BLOCKS=3``) once the plan width holds at least this
#: many full four-column groups per SM (``width // 4 >= 2 * sm_count``).
_A1_R4_BC4_MIN_CTAS_PER_SM = 2


def _cuda_smem_bytes(cuda_kind: str, rate: int, bc: int) -> int:
    """Per-block shared memory bytes required by ``window_viterbi.cu`` for ``(cuda_kind, rate, bc)``.

    Mirrors ``FanSpec::SMEM_BYTES`` for the dynamic-smem low-rate kernels (> 48 KiB);
    every other compiled arm fits inside the universal 48 KiB static per-block limit.
    """
    if cuda_kind == "a1" and rate == 1:
        return 2 * bc * (1 << (14 - 1)) * 4                   # 65,536 B at BC=1
    if cuda_kind == "a2_u8" and rate <= 2:
        table_bytes = (1 << 14) + 256 * 8                     # 18,432 B code table + float2[256]
        return table_bytes + 2 * bc * (1 << (14 - rate)) * 4  # 83,968 B (R=1 or R=2 BC=2), 51,200 B (R=2 BC=1)
    return 48 << 10


def _device_max_smem_optin(device) -> "int | None":
    """Maximum per-block opt-in shared memory on CUDA ``device``, or ``None`` off CUDA."""
    if torch.device(device).type != "cuda":
        return None
    props = torch.cuda.get_device_properties(device)
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if isinstance(optin, int) and optin > 0:
        return optin
    per_block = getattr(props, "shared_memory_per_block", None)
    if isinstance(per_block, int) and per_block > 0:
        return per_block
    return 48 << 10


def _cuda_bc(cuda_kind: str, rate: int, width: int, sm_count: int,
             *, max_smem: "int | None" = None) -> int:
    """Columns per CTA for the CUDA C++ kernel, derived from ``sm_count`` and ``max_smem``.

    Keeps at least one CTA per SM on narrow widths and scales up to four
    columns per CTA on wide batches (two columns at ``R <= 3``, whose
    per-column class buffer is at least 2048 floats; one at ``R = 1``, whose
    two 8192-float buffers already take 64 KiB of the 99 KiB a CTA can hold;
    at arity-1 ``R=4``, ``BC=4`` begins at
    ``4 * _A1_R4_BC4_MIN_CTAS_PER_SM * sm_count`` columns, i.e. at least
    ``_A1_R4_BC4_MIN_CTAS_PER_SM * sm_count`` full four-column groups).
    When ``max_smem`` is given, narrows ``bc`` by powers of two until the CTA's
    shared-memory footprint fits the device's opt-in per-block limit.
    """
    sm = max(1, int(sm_count))
    if rate == 1:
        bc = 1
    elif rate <= 3:
        bc = 2 if width >= 2 * sm else 1
    elif cuda_kind == "a1" and rate == 4:
        # BC=4 uses 256-thread double-buffered CTAs (32 KiB static SMEM,
        # MIN_BLOCKS=3).  Below 2 * sm full four-column groups, BC=2 (16 KiB,
        # MIN_BLOCKS=4) doubles CTA count and co-resides better alongside R=3;
        # at width >= 4 * _A1_R4_BC4_MIN_CTAS_PER_SM * sm (at least 2 * sm full
        # four-column groups), BC=4 halves FP32 table loads per column.
        if width >= 4 * _A1_R4_BC4_MIN_CTAS_PER_SM * sm:
            bc = 4
        else:
            bc = 2 if width >= sm else 1
    elif width >= 4 * sm:
        bc = 4
    elif width >= sm:
        bc = 2
    else:
        bc = 1
    while bc > 1 and max_smem is not None and _cuda_smem_bytes(cuda_kind, rate, bc) > max_smem:
        bc //= 2
    return bc

#: The step kernel's working set is two class-minimum buffers of ``width`` columns; this is the
#: byte budget that sets ``width``.  GB10's L2 is 24 MB and a sixth of it is
#: the knee, with a cliff after it: at L=16, 5.34 s at 4 MB, 6.23 s at 8 MB,
#: 14.59 s at 16 MB (L=14: 1.31 / 1.59 / 3.78 s).  Those numbers are the
#: step-per-launch kernel's, whose buffers crossed L2 between every step;
#: ``_run_best`` keeps a program's buffers on its own SM, and the budget is
#: not remeasured for it.  It is a measurement knob, never a correctness one -- every value returns the same bytes, `sse`
#: included.
_L2_BUDGET = int(os.environ.get("TESSERA_WINDOW_L2_BYTES", "0")) or None
# One alternative was built, measured and dropped; the number is here so
# nobody pays for it twice.  A *register-resident column kernel* -- one block
# per column holding the whole 2^L front in registers for every step, so the
# only traffic is the traceback byte -- is exact and lost: at L=12, R=4,
# 2048x4096 it ran 1.156 s against the then step-per-launch kernel's 0.980 s,
# identical states and identical sse.  The front never leaves the block, but
# tl.min(axis=0, return_indices) and the reshape that shifts the front are
# block-wide barriers twice a step.  The persistent ``_run_best`` is not that
# kernel: it carries 2^(L-R) class minima, not the 2^L front, its scan stays
# thread-local, and it takes one barrier a step.  It is not yet measured
# against the step-per-launch kernel it replaced.

#: Whether the batch is captured as a CUDA graph: unset lets the rules in
#: ``_plan_for_call`` decide, 0 forces the eager loop, 1 captures as soon as a
#: shape is asked for.  Principle 10 asks for graphs where they apply, and here
#: they do: the profiler puts a step at 4.8-4.9 us of kernel while the eager
#: loop takes 9.9 us of wall for it, and replay takes 6.3 us.  Whole-tensor,
#: that is 2x at L=14 and L=16 (2.74 -> 1.34 s, 10.88 -> 5.30 s).  Those
#: numbers are the step-per-launch kernel's, ``1 + steps`` launches a batch;
#: a batch is now two launches, and the graph's gain is not remeasured.
#:
#: An earlier reading here said graphs did not help.  It was wrong and the
#: mistake is worth keeping: it compared a ``cudaEvent`` span against wall,
#: and an event span measures the *stream*, launch gaps included, so it read
#: 19.1 ms of "pure board time" for 21.7 ms of wall and hid exactly the gap
#: the graph closes.  Only the per-kernel profiler number exposes it.
#:
#: Read per CALL, not once at import.  It used to be a module constant, which
#: made it unsweepable from inside one process -- a matched pair could not put
#: the two spellings on one tensor seconds apart, which is the only way to
#: measure either of them on a shared box.  ``encode``'s own graph knob was
#: already per call.
_GRAPH_ENV = "TESSERA_WINDOW_GRAPH"
#: Captures are serialised per process; see ``_WindowPlan.capture``.
_CAPTURE_LOCK = threading.Lock()
#: How many times one shape must be asked for before a PERSISTENT plan is
#: built for it and captured.  A capture is paid once per shape and saves on
#: every call after it, so the only question is whether a shape recurs at all;
#: one is the case that must not pay, since a shape seen once would buy a
#: capture it never replays.  This is the half issue #94 was about: LDLQ hands
#: this function ``ldl_block`` columns at a time, which is ONE batch, and the
#: old break-even rule (six batches a call, ``_GRAPH_MIN_BATCHES``) refused
#: the capture on every one of the hundreds of identical calls a pass makes
#: -- while the same tensor encoded in one call captured and replayed 96
#: times.  The eager and captured spellings were split by whether the caller
#: was compensating, which is not a property the launch stream has any
#: business reading.
#:
#: The other half of that rule -- a call wide enough to amortise its own
#: capture captured INSIDE the call, on a per-call plan, and kept nothing --
#: went with tessera#385.  A batched LDLQ (``encode.encode_units``) makes the
#: narrow calls wide again: ``B`` units' blocks joined along the column axis
#: is one call of ``B * ldl_block`` columns, hundreds of times a pass, at ONE
#: shape.  Under the old rule every one of them paid a fresh capture, and a
#: capture is not only its own nodes: ``torch.cuda.graph`` synchronises the
#: device and empties the caching allocator on entry, so the LDL feedback
#: matmuls between the calls re-allocated from the driver every block.  A
#: wide shape that recurs earns a persistent plan exactly as a narrow one
#: does, and the rule is now one rule.
_WINDOW_GRAPH_MIN_CALLS = 2
#: Keep up to one plan per key in the repeat history. The 18 Qwen4 MoE rungs
#: share 26 native plans across both row counts (a rung's half-width rates run
#: on its full-width plan). Their owned tensors total 406,810,480 bytes at LDLQ
#: width 32 and 6,491,878,120 bytes at width 512.
#: Evict LRU plans until the buffers fit one window scratch budget
#: (``window_cost.window_chunk_bytes`` of the plan's device). A plan larger
#: than that budget can still replay, but occupies the cache alone.
_WINDOW_PLAN_CACHE = 64
#: Plans are **per thread**, and that is a correctness requirement rather than
#: a tuning choice: a plan owns the fronts and the traceback its Viterbi
#: writes, so two threads sharing one would overwrite each other's states, and
#: encoder workers process units concurrently in one process.  The kernel
#: cache above is shared because it is read-only; these are not.
_WINDOW_LOCAL = threading.local()
class _PlanMap(collections.OrderedDict):
    """Weak-referenceable per-thread plan map for cross-thread budget accounting."""


#: Cross-thread registry of live per-thread plan maps plus in-flight persistent
#: plan reservations so concurrent encoder threads share one device budget
#: without leaking on worker exit or double-spending before publication.
#: Uses plain weakrefs (no lock-taking callback) and a reentrant lock so
#: dropping the last reference to an exited worker's map during a scan cannot
#: deadlock.
_PLAN_BUDGET_LOCK = threading.RLock()
_ALL_PLAN_MAPS: list[weakref.ref[_PlanMap]] = []
_INFLIGHT_BY_DEVICE: dict[torch.device, int] = {}


def _device_key(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _retained_bytes_locked(key: torch.device) -> int:
    total = _INFLIGHT_BY_DEVICE.get(key, 0)
    alive: list[weakref.ref[_PlanMap]] = []
    for ref in _ALL_PLAN_MAPS:
        plans = ref()
        if plans is None:
            continue
        alive.append(ref)
        for p in plans.values():
            if _device_key(p.device) == key:
                total += p.buffer_bytes
    _ALL_PLAN_MAPS[:] = alive
    return total


def _thread_retained_bytes_locked(plans, key: torch.device) -> int:
    return sum(p.buffer_bytes for p in plans.values() if _device_key(p.device) == key)


def _release_inflight_locked(key: torch.device, amount: int) -> None:
    updated = _INFLIGHT_BY_DEVICE.get(key, 0) - amount
    if updated <= 0:
        _INFLIGHT_BY_DEVICE.pop(key, None)
    else:
        _INFLIGHT_BY_DEVICE[key] = updated


def _retained_bytes(device) -> int:
    key = _device_key(device)
    with _PLAN_BUDGET_LOCK:
        return _retained_bytes_locked(key)


def _thread_retained_bytes(plans, device) -> int:
    key = _device_key(device)
    with _PLAN_BUDGET_LOCK:
        return _thread_retained_bytes_locked(plans, key)


def _resolve_graph():
    """``True`` to capture, ``False`` to stay eager, ``None`` to let the rules decide."""
    raw = os.environ.get(_GRAPH_ENV, "")
    if raw == "":
        return None
    if raw in ("0", "1"):
        return raw == "1"
    raise ValueError(
        f"{_GRAPH_ENV}={raw!r} is not 0 (eager), 1 (capture) or unset (auto)"
    )


def _window_maps():
    plans = getattr(_WINDOW_LOCAL, "plans", None)
    if plans is None:
        plans = _WINDOW_LOCAL.plans = _PlanMap()
        _WINDOW_LOCAL.seen = collections.OrderedDict()
        with _PLAN_BUDGET_LOCK:
            _ALL_PLAN_MAPS[:] = [ref for ref in _ALL_PLAN_MAPS if ref() is not None]
            _ALL_PLAN_MAPS.append(weakref.ref(plans))
    return plans, _WINDOW_LOCAL.seen


def window_plan_cache_clear() -> None:
    """Drop this thread's cached plans and their graphs.

    For tests, and for a caller that wants the residency back.  It clears the
    calling thread's maps only, which is the same scope they are built in.
    Each dropped plan is drained first: its traceback may still be in flight
    on the stream of the call that used it, and freeing the buffers under it
    would hand the allocator memory that stream is still reading.
    """
    plans, seen = _window_maps()
    with _PLAN_BUDGET_LOCK:
        dropped = list(plans.values())
        plans.clear()
    for plan in dropped:
        plan.drain()
    seen.clear()


def _l2_budget(device) -> int:
    """The byte budget the column width is sized to."""
    return _L2_BUDGET if _L2_BUDGET is not None else _device_l2_budget(device)


@functools.lru_cache(maxsize=8)
def _device_l2_budget(device) -> int:
    """A sixth of this board's L2, memoised.

    ``torch.cuda.get_device_properties`` is a real query and this module was
    making one per call -- which under LDLQ is once per column block per refit
    pass, for a number that is a property of the board and nothing else.  The
    override above is deliberately left OUT of the memo so a test that rebinds
    it is not answered from a cache keyed on the device alone.
    """
    return getattr(torch.cuda.get_device_properties(device),
                   "L2_cache_size", 24 << 20) // 6


def fused_available(device=None) -> bool:
    """Whether the fused path can run on ``device`` (the current device when ``None``).

    ``torch.cuda`` is also how a ROCm build spells HIP, and ``import triton``
    succeeds there too.  Before tessera#481 that was not enough: the NVPTX
    ``_mul`` aborted the Triton JIT on gfx1201 with ``couldn't allocate output
    register for constraint 'f'``, a backend fatal no caller can catch
    (tessera#472).  :func:`_build_mul` now compiles the AMDGCN ``v_mul_f32``
    on a ROCm build, and on gfx1201 the fused paths match the reference bit
    for bit (tessera#481).  A ROCm device is offered the fused path when
    :func:`_native_target` names it: a wave32 device of an architecture in
    :data:`_HIP_QUALIFIED`.  Each device answers for itself, so a gfx1201 beside
    a wave64 or gfx1151 board keeps its fused path and the other board takes
    the reference.  On HIP this reads the device properties, so it initializes
    the runtime.
    """
    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None) and _native_target(device) is None:
        return False
    try:
        import triton  # noqa: F401
    except Exception:                                        # pragma: no cover
        return False
    return True


#: The contraction-proof multiply, per backend.
#:
#: NVPTX first: ``enable_fp_fusion=False`` reaches ptxas as ``--fmad=false``,
#: which is enough for scalar fp32 but not for the packed ``mul.rn.f32x2`` /
#: ``add.rn.f32x2`` the backend emits on Blackwell -- measured, the fused path
#: returned exactly ``fma(d0, d0, e1)`` where the reference returns
#: ``(d0*d0) + e1``, one ulp apart on a third of the elements at arity 2.  An
#: inline-asm multiply is opaque, so every add downstream of it keeps its own
#: rounding, which is the reference's rounding.
#:
#: HIP second: the AMDGCN lane multiply ``v_mul_f32``, opaque for the same
#: reason, under that backend's register class.  On gfx1201 (Triton 3.7.0,
#: ROCm 7.2.4) the window, TCQ and LUT kernels it compiles hold no float
#: multiply-add (``tests/csrc/check_hip_producer_isa.py --triton-hsaco``) and
#: match the reference bit for bit (tessera#481).
_MUL_ASM_NVPTX = ("mul.f32 $0, $1, $2;", "=f,f,f")
_MUL_ASM_HIP = ("v_mul_f32 $0, $1, $2;", "=v,v,v")


def _mul_asm() -> "tuple[str, str]":
    """The ``(template, constraints)`` pair :func:`_build_mul` compiles for ``_mul``.

    One rule, one home: the backend question is answered here, and
    :func:`_build_mul` only splices the answer in for window Viterbi, TCQ, and
    LUT.  ``torch.version.hip`` is read with ``getattr`` because a non-ROCm
    torch may not define the attribute at all.
    """
    if getattr(torch.version, "hip", None):
        return _MUL_ASM_HIP
    return _MUL_ASM_NVPTX


def _build_mul():
    """Select the contraction-proof literal ``_mul`` before Triton traces a kernel.

    Two spellings of ONE multiply, selected here -- at build time, in plain
    Python -- and never inside the traced body: the Triton JIT refuses a call
    to an ordinary function from inside a kernel (``RuntimeError: Unsupported
    function referenced``), so :func:`_mul_asm` picks which literal-baked
    definition exists and the encoder kernels close over that name.  On
    Blackwell, ``enable_fp_fusion=False`` reaches ptxas as ``--fmad=false``
    for scalar fp32, but NVPTX still contracts packed ``mul.rn.f32x2`` /
    ``add.rn.f32x2`` into FMA (1 ulp apart on a third of arity-2 elements);
    inline asm keeps each multiply opaque so downstream adds keep reference
    rounding.
    """
    import triton
    import triton.language as tl

    if _mul_asm() == _MUL_ASM_HIP:
        @triton.jit
        def _mul(a, b):
            return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2;", "=v,v,v", [a, b],
                                             dtype=tl.float32, is_pure=True, pack=1)
    else:
        @triton.jit
        def _mul(a, b):
            return tl.inline_asm_elementwise("mul.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                             dtype=tl.float32, is_pure=True, pack=1)

    return _mul


_Kernels = collections.namedtuple("_Kernels", "step final traceback")


def _build():
    import triton
    import triton.language as tl

    _mul = _build_mul()

    @triton.jit
    def _tile_indices(axis: tl.constexpr, block: tl.constexpr):
        return tl.program_id(axis).to(tl.int64) * block + tl.arange(0, block)

    @triton.jit
    def _path_cost(prev, branch):
        # A non-finite branch must win even in an unreachable class. Its
        # -inf survives every later finite addition and minimum in the column.
        return tl.where(tl.abs(branch) < float("inf"), prev + branch, -float("inf"))

    @triton.jit
    def _candidate(best_in, base, f, low, li, mask_c, mask_l, x0, w0,
                   xptr, wptr, table, xoff, cols, ARITY: tl.constexpr,
                   RATE: tl.constexpr, HAS_W: tl.constexpr):
        state = f * low + li                             # [BL]
        prev = tl.load(best_in + base + (state >> RATE)[None, :],
                       mask=mask_c[:, None] & mask_l[None, :], other=float("inf"))
        d = x0 - tl.load(table + state * ARITY, mask=mask_l,
                         other=0.0)[None, :]
        cost = _mul(d, d)
        if HAS_W:
            cost = _mul(cost, w0)
        for k in tl.static_range(1, ARITY):
            d = tl.load(xptr + xoff + k * cols, mask=mask_c,
                        other=0.0)[:, None] \
                - tl.load(table + state * ARITY + k, mask=mask_l,
                          other=0.0)[None, :]
            e = _mul(d, d)
            if HAS_W:
                e = _mul(e, tl.load(wptr + xoff + k * cols, mask=mask_c,
                                    other=0.0)[:, None])
            cost = cost + e
        return _path_cost(prev, cost)

    @triton.jit
    def _class_step(best_in, best_out, back, xptr, wptr, table, ci, mask_c,
                    loff, goff, cols, steps, step, low,
                    ARITY: tl.constexpr, FAN: tl.constexpr, RATE: tl.constexpr,
                    HAS_W: tl.constexpr, BACK_U8: tl.constexpr,
                    BL: tl.constexpr, BC: tl.constexpr,
                    SCAN_UNROLL: tl.constexpr):
        """One trellis step for this program's columns, carrying the class minimum.

        Substituting ``cost_s[f*LOW + c] = best_(s-1)[(f*LOW + c) >> R] +
        B_(s-1)(f*LOW + c)`` into the class minimum removes the front from the
        recurrence:

            best_s[c]  = min over f of that sum        (first minimal f)
            back[s][c] = that argmin

        Compare candidates in state order with a strict minimum. This keeps the
        first predecessor on ties and preserves the reference's fp32 rounding.
        ``step`` is the step whose targets the branch reads; the result is
        class minimum ``step + 1``.
        """
        base = ci[:, None] * low                                 # [BC, 1]
        xoff = step * (ARITY * cols) + goff + ci
        # Reuse the first target and weight across all predecessors.
        x0 = tl.load(xptr + xoff, mask=mask_c, other=0.0)[:, None]
        if HAS_W:
            w0 = tl.load(wptr + xoff, mask=mask_c, other=0.0)[:, None]
        else:
            w0 = 1.
        row = back + (loff + ci)[:, None] * (steps * low) + (step + 1) * low
        for c0 in range(0, low, BL):
            li = c0 + tl.arange(0, BL).to(tl.int64)              # classes c
            mask_l = li < low
            m2 = mask_c[:, None] & mask_l[None, :]
            best = tl.full([BC, BL], float("inf"), tl.float32)
            pred = tl.zeros([BC, BL], dtype=tl.int32)
            if SCAN_UNROLL <= 0:
                for f in tl.static_range(0, FAN):
                    cand = _candidate(best_in, base, f, low, li, mask_c, mask_l, x0, w0,
                                      xptr, wptr, table, xoff, cols, ARITY, RATE, HAS_W)
                    take = cand < best
                    best = tl.where(take, cand, best)
                    pred = tl.where(take, f, pred)
            else:
                for f in tl.range(0, FAN, loop_unroll_factor=SCAN_UNROLL):
                    cand = _candidate(best_in, base, f, low, li, mask_c, mask_l, x0, w0,
                                      xptr, wptr, table, xoff, cols, ARITY, RATE, HAS_W)
                    take = cand < best
                    best = tl.where(take, cand, best)
                    pred = tl.where(take, f, pred)
            tl.store(best_out + base + li[None, :], best, mask=m2)
            if BACK_U8:
                tl.store(row + li[None, :], pred.to(tl.uint8), mask=m2)
            else:
                tl.store(row + li[None, :], pred, mask=m2)

    @triton.jit
    def _min_first(b0, p0, b1, p1):
        """Associative exact-tie minimum over ``(cost, pred)`` (smaller ``pred`` wins ties).

        ``_path_cost`` maps every non-finite branch to ``-inf``, never ``NaN``, so
        ``(cost, pred)`` forms a strict total order identical to sequential ``<`` scan.
        """
        take = (b1 < b0) | ((b1 == b0) & (p1 < p0))
        return tl.where(take, b1, b0), tl.where(take, p1, p0)

    @triton.jit
    def _class_step_bf(best_in, best_out, back, xptr, wptr, table, col,
                       loff, goff, cols, steps, step, low,
                       ARITY: tl.constexpr, FAN: tl.constexpr, RATE: tl.constexpr,
                       HAS_W: tl.constexpr, BACK_U8: tl.constexpr,
                       BL: tl.constexpr, BF: tl.constexpr,
                       LOW_LE_FAN: tl.constexpr, SCAN_UNROLL: tl.constexpr):
        """One trellis step for one column, parallelising ``BF`` predecessors across warps."""
        base = col * low
        xoff = step * (ARITY * cols) + goff + col
        x0 = tl.load(xptr + xoff)
        if HAS_W:
            w0 = tl.load(wptr + xoff)
        else:
            w0 = 1.0
        if ARITY >= 2:
            x1 = tl.load(xptr + xoff + cols)
            if HAS_W:
                w1 = tl.load(wptr + xoff + cols)
            else:
                w1 = 1.0
        li = tl.arange(0, BL).to(tl.int64)
        fi_off = tl.arange(0, BF).to(tl.int64)
        best = tl.full([BF, BL], float("inf"), tl.float32)
        pred = tl.zeros([BF, BL], dtype=tl.int32)
        for f0 in tl.range(0, FAN, BF, loop_unroll_factor=SCAN_UNROLL):
            fi = f0 + fi_off
            state = fi[:, None] * low + li[None, :]
            if LOW_LE_FAN:
                prev = tl.load(best_in + base + ((fi * low) >> RATE))[:, None]
            else:
                prev = tl.load(best_in + base + (state >> RATE))
            d0 = x0 - tl.load(table + state * ARITY)
            cost = _mul(d0, d0)
            if HAS_W:
                cost = _mul(cost, w0)
            if ARITY >= 2:
                d1 = x1 - tl.load(table + state * ARITY + 1)
                e1 = _mul(d1, d1)
                if HAS_W:
                    e1 = _mul(e1, w1)
                cost = cost + e1
            for k in tl.static_range(2, ARITY):
                xk = tl.load(xptr + xoff + k * cols)
                dk = xk - tl.load(table + state * ARITY + k)
                ek = _mul(dk, dk)
                if HAS_W:
                    ek = _mul(ek, tl.load(wptr + xoff + k * cols))
                cost = cost + ek
            cand = _path_cost(prev, cost)
            take = cand < best
            best = tl.where(take, cand, best)
            pred = tl.where(take, tl.broadcast_to(fi[:, None].to(tl.int32), [BF, BL]), pred)
        best_1d, pred_1d = tl.reduce((best, pred), axis=0, combine_fn=_min_first)
        tl.store(best_out + base + li, best_1d)
        row = back + (loff + col) * (steps * low) + (step + 1) * low
        if BACK_U8:
            tl.store(row + li, pred_1d.to(tl.uint8))
        else:
            tl.store(row + li, pred_1d)

    @triton.jit
    def _run_best(best_a, best_b, back, xptr, wptr, table, ctl,
                  cols, steps, low,
                  ARITY: tl.constexpr, FAN: tl.constexpr, RATE: tl.constexpr,
                  HAS_W: tl.constexpr, BACK_U8: tl.constexpr,
                  BL: tl.constexpr, BC: tl.constexpr,
                  BF: tl.constexpr, LOW_LE_FAN: tl.constexpr,
                  SCAN_UNROLL: tl.constexpr):
        """Every class-minimum step of one batch, in one launch.

        A program owns ``BC`` whole columns: every class of them, at every
        step.  Columns are independent, so the only ordering a step needs is
        that this program's previous step has landed, and a block barrier
        gives exactly that.  The two buffers of class minima alternate; the
        last step's minima are in ``best_a`` when ``steps - 1`` is even and in
        ``best_b`` when it is odd, which is the buffer the epilogue reads.

        When ``BF > 1`` (``BC == 1``, ``BL == low < 1024``), the program splits
        the ``FAN`` predecessor scan across ``BF`` rows of a ``[BF, BL]`` tile
        to keep full warp occupancy at narrow class counts (e.g. ``L=14, R=7``),
        then reduces ``axis=0`` with exact first-minimal tie breaking.

        The start is pinned: state 0 at zero cost, every other state at
        infinity, so class 0 is 0 and every other class is infinity.  The
        first predecessor wins ties, so every initial predecessor is 0.
        """
        goff = tl.load(ctl + 0)
        loff = tl.load(ctl + 1)
        m = tl.load(ctl + 2)
        cols = tl.cast(cols, tl.int64)
        steps = tl.cast(steps, tl.int64)
        low = tl.cast(low, tl.int64)
        if BF > 1:
            col = tl.program_id(0).to(tl.int64)
            if col >= m:
                return
            li = tl.arange(0, BL).to(tl.int64)
            tl.store(best_a + col * low + li, tl.where(li == 0, 0.0, float("inf")))
            start = back + (loff + col) * (steps * low)
            if BACK_U8:
                tl.store(start + li, tl.zeros([BL], dtype=tl.uint8))
            else:
                tl.store(start + li, tl.zeros([BL], dtype=tl.int32))
            tl.debug_barrier()
            for step in range(0, steps - 1, 2):
                _class_step_bf(best_a, best_b, back, xptr, wptr, table, col,
                               loff, goff, cols, steps, step, low,
                               ARITY, FAN, RATE, HAS_W, BACK_U8, BL, BF,
                               LOW_LE_FAN, SCAN_UNROLL)
                tl.debug_barrier()
                if step + 1 < steps - 1:
                    _class_step_bf(best_b, best_a, back, xptr, wptr, table, col,
                                   loff, goff, cols, steps, step + 1, low,
                                   ARITY, FAN, RATE, HAS_W, BACK_U8, BL, BF,
                                   LOW_LE_FAN, SCAN_UNROLL)
                    tl.debug_barrier()
        else:
            ci = _tile_indices(0, BC)            # columns
            mask_c = ci < m
            start = back + (loff + ci)[:, None] * (steps * low)
            for c0 in range(0, low, BL):
                li = c0 + tl.arange(0, BL).to(tl.int64)
                m2 = mask_c[:, None] & (li < low)[None, :]
                val = tl.broadcast_to(tl.where(li[None, :] == 0, 0.0, float("inf")), (BC, BL))
                tl.store(best_a + ci[:, None] * low + li[None, :], val, mask=m2)
                if BACK_U8:
                    tl.store(start + li[None, :], tl.zeros([BC, BL], dtype=tl.uint8), mask=m2)
                else:
                    tl.store(start + li[None, :], tl.zeros([BC, BL], dtype=tl.int32), mask=m2)
            tl.debug_barrier()
            for step in range(0, steps - 1, 2):
                _class_step(best_a, best_b, back, xptr, wptr, table, ci, mask_c,
                            loff, goff, cols, steps, step, low, ARITY, FAN, RATE,
                            HAS_W, BACK_U8, BL, BC, SCAN_UNROLL)
                tl.debug_barrier()
                if step + 1 < steps - 1:
                    _class_step(best_b, best_a, back, xptr, wptr, table, ci, mask_c,
                                loff, goff, cols, steps, step + 1, low, ARITY, FAN, RATE,
                                HAS_W, BACK_U8, BL, BC, SCAN_UNROLL)
                    tl.debug_barrier()

    @triton.jit(do_not_specialize=["step"])
    def _final_best(best_in, dst, xptr, wptr, table, ctl, cols, step, low,
                    ARITY: tl.constexpr, FAN: tl.constexpr, SIZE: tl.constexpr,
                    HAS_W: tl.constexpr, BL: tl.constexpr, BC: tl.constexpr):
        """Write the final path cost for each state and column.

        A non-finite branch contributes negative infinity. The column minimum
        carries this value to the cost check after traceback.
        """
        goff = tl.load(ctl + 0)
        loff = tl.load(ctl + 1)
        m = tl.load(ctl + 2)
        cols = tl.cast(cols, tl.int64)
        li = _tile_indices(0, BL)
        ci = _tile_indices(1, BC)
        mask_l = li < low
        mask_c = ci < m
        best = tl.load(best_in + ci[:, None] * low + li[None, :],
                       mask=mask_c[:, None] & mask_l[None, :], other=float("inf"))
        state = li[None, :, None] * FAN + tl.arange(0, FAN)[None, None, :]
        ml3 = mask_l[None, :, None]
        mc3 = mask_c[:, None, None]
        xoff = step * (ARITY * cols) + goff + ci
        d = tl.load(xptr + xoff, mask=mask_c, other=0.0)[:, None, None] \
            - tl.load(table + state * ARITY, mask=ml3, other=0.0)
        cost = _mul(d, d)
        if HAS_W:
            cost = _mul(cost, tl.load(wptr + xoff, mask=mask_c, other=0.0)[:, None, None])
        for k in tl.static_range(1, ARITY):
            d = tl.load(xptr + xoff + k * cols, mask=mask_c, other=0.0)[:, None, None] \
                - tl.load(table + state * ARITY + k, mask=ml3, other=0.0)
            e = _mul(d, d)
            if HAS_W:
                e = _mul(e, tl.load(wptr + xoff + k * cols, mask=mask_c,
                                    other=0.0)[:, None, None])
            cost = cost + e
        cost = _path_cost(best[:, :, None], cost)
        tl.store(dst + (loff + ci)[:, None, None] * SIZE
                 + state, cost, mask=mc3 & ml3)

    @triton.jit
    def _traceback(back, final_state, states, n, cols, steps, low, col0,
                   RATE: tl.constexpr, SHIFT: tl.constexpr, BC: tl.constexpr):
        """The shift register run backwards: ``s = (pred << (L-R)) | (s >> R)``."""
        cols = tl.cast(cols, tl.int64)
        low = tl.cast(low, tl.int64)
        ci = _tile_indices(0, BC)
        mask = ci < n
        s = tl.load(final_state + ci, mask=mask, other=0).to(tl.int32)
        cbase = ci * (steps * low)
        for i in range(0, steps):
            t = steps - 1 - i
            tl.store(states + t * cols + col0 + ci, s.to(tl.int64), mask=mask)
            lowbits = s >> RATE
            p = tl.load(back + cbase + t * low + lowbits, mask=mask, other=0).to(tl.int32)
            s = (p << SHIFT) | lowbits

    return _Kernels(_run_best, _final_best, _traceback)


_CACHE: dict = {}
_BUILT_KERNELS = None


def _kernels():
    global _BUILT_KERNELS
    if "k" not in _CACHE:
        _BUILT_KERNELS = _build()
        _CACHE["k"] = _BUILT_KERNELS
    return _CACHE["k"]


def _triton_override_active() -> bool:
    """True when a test or screen explicitly selects Triton knobs or spies on ``_CACHE['k']``."""
    if os.environ.get(_BEST_TILE_ENV) or os.environ.get(_SCAN_UNROLL_ENV):
        return True
    return "k" in _CACHE and _CACHE["k"] is not _BUILT_KERNELS


#: The L=14 rates ``window_viterbi.cu`` compiles, per CUDA C++ kernel kind:
#: arity 1 over a dense FP32 table, arity 2 over an ``IndexedWindowTable``.
_CUDA_RATES = {"a1": range(1, 15), "a2_u8": range(1, 9)}


def _select_cuda_kind(device, window_bits: int, rate: int, arity: int,
                      has_u8_table: bool) -> "str | None":
    """Return the CUDA C++ kernel variant for this shape, or ``None`` for Triton."""
    kind = "a1" if arity == 1 else "a2_u8" if arity == 2 and has_u8_table else None
    if (kind is None or window_bits != 14 or rate not in _CUDA_RATES[kind]
            or _front_refusal() or _triton_override_active()):
        return None
    if _cuda_ext(device) is None:
        return None
    max_smem = _device_max_smem_optin(device)
    if max_smem is not None and _cuda_smem_bytes(kind, rate, 1) > max_smem:
        return None
    return kind


def has_native_cuda_kernel(device, window_bits: int, rate: int,
                           vectors: torch.Tensor | IndexedWindowTable) -> bool:
    """Return whether the fused path selects CUDA C++ for this table and rate."""
    return _select_cuda_kind(device, window_bits, rate, int(vectors.shape[1]),
                             isinstance(vectors, IndexedWindowTable)) is not None


#: Zero selects a flat scan. Positive values unroll the runtime loop.
_SCAN_UNROLL_ENV = "TESSERA_WINDOW_SCAN_UNROLL"


def _resolve_scan_unroll() -> int:
    raw = os.environ.get(_SCAN_UNROLL_ENV)
    if raw is None or raw == "":
        # _run_best on sm_121a (Triton 3.8, L=14, R 1..8, arity 1 and 2,
        # weighted or not), read from live GB10 cubins: unroll 2 spills nothing
        # at any rate.  R=3 and R=4 (BF=1, 16 warps/CTA) compile to 40 regs and
        # 48/48 warps/SM; R=5..8 (BF-tiled 16-warp CTAs via _fan_tile) compile
        # to ~58-66 regs (~32 warps/SM, 0 spills, 0 inner-loop barriers at R=7).
        # The retired front-form _step used 32
        # (docs/measurements/tessera-window-viterbi-scan-2026-09-02.md).
        return 2
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{_SCAN_UNROLL_ENV}={raw!r} is not an integer unroll factor") from exc


def _tile(fan: int, low: int, n: int):
    """Tile the final step over states and columns."""
    bl = 1
    while bl < low and bl * fan < 1024:
        bl *= 2
    bl = min(bl, low)
    bc = 1
    while bc < n and bl * fan * bc < 2048:
        bc *= 2
    warps = max(1, min(8, (bl * fan * bc) // 512))
    return bl, bc, warps


def _tile_best(low: int, n: int, props):
    """One column per program, its classes swept in tiles of at most 1024.

    A program carries its columns through every step, so the classes of a
    column cannot be split across programs and the grid is the column count.
    Packing columns would only shrink that grid; it is taken only to fill one
    warp at a narrow class count.  Two elements per lane, as the step-per-launch
    kernel's wide screen used, up to sixteen warps.  Unmeasured on the
    persistent kernel: ``TESSERA_WINDOW_BEST_TILE`` is the screen.
    """
    lanes = props.warp_size
    bc = min(1 << max(0, n - 1).bit_length(), max(1, lanes // low))
    bl = min(low, 1024)
    return bl, bc, max(1, min(16, bl * bc // (2 * lanes)))


#: Override BL, BC and WARPS for tile screens. The plan key includes the override.
_BEST_TILE_ENV = "TESSERA_WINDOW_BEST_TILE"


def _resolve_tile_best(low: int, n: int, props):
    raw = os.environ.get(_BEST_TILE_ENV)
    if raw is None or raw == "":
        return _tile_best(low, n, props)
    parts = raw.split(",")
    if len(parts) != 3:
        raise ValueError(
            f"{_BEST_TILE_ENV}={raw!r} is not BL,BC,WARPS")
    try:
        bl, bc, warps = (int(x) for x in parts)
    except ValueError as exc:
        raise ValueError(
            f"{_BEST_TILE_ENV}={raw!r} is not three integers") from exc
    for name, v, hi in (("BL", bl, 1 << 16), ("BC", bc, 1 << 16),
                        ("WARPS", warps, 32)):
        # Triton takes powers of two for a block size and for a warp count,
        # and rejects them late and obscurely.  Refuse here, where the name of
        # the setting is still in hand.
        if v < 1 or v > hi or (v & (v - 1)):
            raise ValueError(
                f"{_BEST_TILE_ENV}={raw!r}: {name}={v} is not a power of two "
                f"in [1, {hi}]")
    return bl, bc, warps


def _fan_tile(fan: int, low: int, bl: int, bc: int, warps: int, props,
              scan_unroll: int = 1) -> tuple[int, int]:
    """Parallelise the predecessor scan when one column's classes underfill the tile.

    When a single column's entire class vector fits below 1024 elements (e.g.
    ``L=14, R=7`` has ``low=128, fan=128``), tiling only along ``low`` leaves a
    2-warp CTA that starves SMs at narrow LDLQ batch widths.  Filling up to
    1024 elements across ``(BF, BL)`` restores 16 warps per CTA and divides the
    serial predecessor loop by ``BF``.  Explicit ``TESSERA_WINDOW_BEST_TILE``
    overrides and flat static scans (``scan_unroll <= 0``) keep ``BF=1``.
    """
    raw = os.environ.get(_BEST_TILE_ENV)
    if (raw is not None and raw != "") or scan_unroll <= 0:
        return 1, warps
    if bc == 1 and bl == low and bl < 1024 and fan >= 2:
        bf = min(fan, 1024 // bl)
        lanes = props.warp_size
        return bf, max(warps, min(16, (bl * bf) // (2 * lanes)))
    return 1, warps


def _back_row(cuda_kind, fan: int, low: int):
    """Return the number of elements and their dtype for one traceback row."""
    if cuda_kind is None:
        return low, traceback_dtype(fan)
    row = traceback_row_bytes(fan, low, native=True)
    return (row // 2, torch.int16) if fan > 256 else (row, torch.uint8)


def _back_row_bytes(cuda_kind, fan: int, low: int) -> int:
    elements, dtype = _back_row(cuda_kind, fan, low)
    return elements * dtype.itemsize


def _layout(device, low: int, cols: int, chunk: int):
    """Fit two fp32 buffers of class minima in the column budget.

    Each descriptor holds the global column offset, the offset in the chunk,
    and the number of columns in the batch.
    """
    nmax = min(chunk, cols)
    width = max(1, min(_l2_budget(device) // (2 * low * 4), nmax))
    descs = []
    for start in range(0, cols, chunk):
        n = min(chunk, cols - start)
        for c0 in range(0, n, width):
            descs.append((start + c0, c0, min(width, n - c0)))
    return nmax, width, descs


class _CaptureUnsyncedError(RuntimeError):
    """A failed graph capture left work on its warm stream that the caller is not ordered after."""


def _join(current, warm):
    """Order ``current`` after ``warm``, or else drain ``warm``.

    After a failed capture the caller's stream can run work over the
    buffers that the warm-up writes on ``warm``: the TCQ plan's eager
    fallback, or a later call that reuses their memory.  When neither step
    works, those buffers can still be written, and the caller must drop the
    plan without running it.
    """
    try:
        current.wait_stream(warm)
    except Exception:
        try:
            warm.synchronize()
        except Exception as error:
            raise _CaptureUnsyncedError(
                "the capture could neither order the caller after its warm "
                "stream nor drain it, so the plan's buffers can still be written"
            ) from error
        raise


def _record_on(plan, stream):
    """Record each CUDA buffer of ``plan`` on ``stream``.

    The caching allocator orders the reuse of a freed block only after the
    stream that allocated it.  A plan that another stream writes can be freed
    with no drain: a failed capture's warm-up, or a worker that exits with its
    plans cached.  Recording makes the free wait for ``stream`` too.
    """
    for name in type(plan).__slots__:
        buffer = getattr(plan, name, None)
        if getattr(buffer, "is_cuda", False):
            buffer.record_stream(stream)


def _capture_graph(plan, work):
    """Warm ``work`` on a side stream, then capture it as one graph on ``plan.device``.

    The plan's device is current throughout (tessera#2965): ATen and Triton run
    on the current device and its stream, so a capture opened on another
    device records nothing.  Each CUDA tensor of the plan is recorded on the
    warm stream before the warm-up writes it, so a plan dropped after a failed
    capture does not free memory that ``warm`` can still write.  ``_join``
    orders the caller after the warm-up even when the warm-up raises.
    ``torch.cuda.graph`` selects the caller's stream again only after
    ``capture_end`` returns, so the outer ``torch.cuda.stream`` does it when
    the capture raises.
    """
    with _CAPTURE_LOCK, torch.cuda.device(plan.device):
        current = torch.cuda.current_stream(plan.device)
        warm = torch.cuda.Stream(device=plan.device)
        warm.wait_stream(current)
        _record_on(plan, warm)
        try:
            with torch.cuda.stream(warm):
                work()             # compiles and warms; capture runs nothing
        finally:
            _join(current, warm)
        graph = torch.cuda.CUDAGraph()
        with (torch.cuda.stream(warm),
              torch.cuda.graph(graph, stream=warm, capture_error_mode="thread_local")):
            work()
    return graph


def _plan_buffers(*, device, rows, cols, arity, size, rate, chunk, has_weights,
                  owns_input, cuda_kind=None, gvec_rows: int = 0):
    """Exact tensor layout and byte footprint shared by admission and ``_WindowPlan``."""
    steps = rows // arity
    fan = 1 << rate
    low = size >> rate
    back_width, back_dtype = _back_row(cuda_kind, fan, low)
    nmax, width, descs = _layout(device, low, cols, chunk)
    if cuda_kind is not None:
        buffers = {
            "states_buf": ((steps, nmax), torch.long),
            "final_cost": ((nmax,), torch.float32),
        }
    else:
        buffers = {
            "front_all": ((nmax, size), torch.float32),
            "cur": ((width, low), torch.float32),
            "nxt": ((width, low), torch.float32),
        }
    buffers["back"] = ((nmax, steps, back_width), back_dtype)
    buffers["ctl"] = ((3,), torch.int32)
    if owns_input:
        buffers["tuples"] = ((steps, arity, cols), torch.float32)
        if has_weights:
            buffers["wrows"] = buffers["tuples"]
        if cuda_kind == "a2_u8":
            buffers["wcodes"] = ((size,), torch.uint8)
            buffers["gvecs"] = ((gvec_rows, arity), torch.float32)
        else:
            buffers["table"] = ((size, arity), torch.float32)
    buffer_bytes = (3 * torch.int32.itemsize * len(descs)
                    + sum(math.prod(shape) * dtype.itemsize
                          for shape, dtype in buffers.values()))
    return nmax, width, descs, back_dtype, buffers, buffer_bytes


class _WindowPlan:
    """One window Viterbi's tensors, and the graph that replays its batch.

    ``one_batch`` is **the definition** of the fused window trellis -- the
    per-call path and the persistent path both execute this method, so they
    cannot drift.  What differs between them is only where the tensors come
    from: a per-call plan points straight at the caller's targets and throws
    its scratch away, and a persistent plan owns both so the addresses are
    stable enough to capture once and replay for every later call.

    Why a persistent plan at all (issue #94): every batch is the same
    launches at the same pointers, with only the three-integer
    descriptor moving, and the descriptor lives on the device so one capture
    covers every batch.  A call wide enough to run six batches used to
    capture inside itself, and keep nothing.  LDLQ makes the calls narrow
    instead of few -- ``ldl_block`` columns is ONE batch -- so the same tensor,
    same table, same rate ran captured when it was encoded in one call and
    eager when it was encoded in ``cols / ldl_block`` of them, hundreds of
    times a pass, plus a fresh allocate and a fresh board query each time.
    A batched LDLQ (tessera#385) then made those hundreds of calls wide, and
    the per-call capture would have been paid hundreds of times; the plan is
    now persistent at every width (``_plan_for_call``).
    """

    __slots__ = ("device", "rows", "cols", "arity", "size", "rate", "chunk",
                 "steps", "fan", "low", "back_u8", "nmax", "width",
                 "bl", "bc", "warps", "scan_unroll", "grid", "owns_input", "tuples", "wrows", "table", "front_all",
                 "back", "cur", "nxt", "ctl", "desc", "descs", "batches", "graph",
                 "done", "bbl", "bbc", "bbf", "bwarps", "bgrid",
                 "buffer_bytes", "cuda_kind", "cuda_ext", "states_buf", "final_cost", "wcodes", "gvecs")

    def __init__(self, *, device, rows, cols, arity, size, rate, chunk,
                 has_weights, owns_input, cuda_kind=None, gvec_rows: int = 0, reserve=None):
        self.device, self.rows, self.cols = device, rows, cols
        self.arity, self.size, self.rate, self.chunk = arity, size, rate, chunk
        self.owns_input = owns_input
        self.cuda_kind = cuda_kind
        self.cuda_ext = _cuda_ext(device) if cuda_kind is not None else None
        self.steps = steps = rows // arity
        self.fan = fan = 1 << rate
        self.low = low = size >> rate
        nmax, width, descs, back_dtype, buffers, buffer_bytes = _plan_buffers(
            device=device, rows=rows, cols=cols, arity=arity, size=size, rate=rate,
            chunk=chunk, has_weights=has_weights, owns_input=owns_input,
            cuda_kind=cuda_kind, gvec_rows=gvec_rows)
        self.back_u8 = back_dtype == torch.uint8
        self.nmax, self.width = nmax, width

        if cuda_kind is not None:
            props = torch.cuda.get_device_properties(device)
            self.front_all = self.cur = self.nxt = None
            self.bl = self.bc = self.warps = self.scan_unroll = 0
            self.bbc = _cuda_bc(cuda_kind, rate, width, props.multi_processor_count,
                                max_smem=_device_max_smem_optin(device))
            self.bbl = low
            self.bbf = self.bwarps = 0
            self.grid = ()
            self.bgrid = ((width + self.bbc - 1) // self.bbc,)
        else:
            import triton

            self.states_buf = self.final_cost = None

            self.bl, self.bc, self.warps = _tile(fan, low, width)
            props = torch.cuda.get_device_properties(device)
            self.scan_unroll = _resolve_scan_unroll()
            bbl, bbc, bwarps = _resolve_tile_best(low, width, props)
            bbf, bwarps = _fan_tile(fan, low, bbl, bbc, bwarps, props, self.scan_unroll)
            self.bbl, self.bbc, self.bbf, self.bwarps = bbl, bbc, bbf, bwarps
            self.grid = (triton.cdiv(low, self.bl), triton.cdiv(width, self.bc))
            self.bgrid = (triton.cdiv(width, self.bbc),)

        self.descs = descs
        self.batches = len(descs)
        self.tuples = self.wrows = self.table = self.wcodes = self.gvecs = None
        self.buffer_bytes = buffer_bytes
        if reserve is not None:
            reserve(self.buffer_bytes)
        for name, (shape, dtype) in buffers.items():
            setattr(self, name, torch.empty(shape, dtype=dtype, device=device))
        self.desc = torch.tensor(descs, dtype=torch.int32, device=device)
        self.graph = None
        # The fence a cache hit waits on before touching this plan's scratch:
        # recorded after the LAST reader of ``back`` (the traceback launch).
        # No host sync covers it: the chunk loop never waits on the device.
        self.done = None

    def wait_previous(self):
        """Order this call's writes after the previous call's last reader.

        Thread-local caching stops two THREADS from sharing a plan; it does
        not stop one thread from replaying a cached plan under a second CUDA
        stream while the first stream's traceback is still reading
        ``self.back`` (issue #244).  Waiting on ``done`` from the new call's
        current stream closes that: it is a stream-level wait, free when the
        two streams are one, and never a device-wide synchronize.
        """
        if self.done is not None:
            torch.cuda.current_stream(self.device).wait_event(self.done)

    def record_done(self):
        """Record the fence ``wait_previous`` waits on, after the traceback."""
        if self.done is None:
            self.done = torch.cuda.Event()
        self.done.record(torch.cuda.current_stream(self.device))

    def drain(self):
        """Host-wait until this plan's last reader has finished.

        For eviction and cache clearing: after this the plan's buffers may be
        freed even though the caching allocator only orders their reuse
        against the stream they were allocated on, not the stream the last
        call ran them on.
        """
        if self.done is not None:
            self.done.synchronize()

    def bind(self, targets, vectors, weights, window_codes=None, grid_vectors=None):
        """Point the plan at this call's inputs, copying only if it owns them.

        The copy is exact: ``copy_`` into an fp32 buffer rounds a wider source
        the way ``.float()`` does, and an fp32 source is moved unchanged.  So
        both spellings hand the kernels the identical bits, which is what lets
        ``tests/test_window_graph`` demand byte equality rather than a
        tolerance.  Staging runs under ``no_grad()`` with detached sources so
        grad-bearing callers never attach autograd history to cached buffers.
        A persistent plan copies the call's columns into the first ``cols`` of
        its ``self.cols``.
        """
        steps, arity, cols = self.steps, self.arity, targets.shape[-1]
        with torch.no_grad():
            t = targets.detach()
            v = None if vectors is None else vectors.detach()
            w = None if weights is None else weights.detach()
            wc = None if window_codes is None else window_codes.detach()
            gv = None if grid_vectors is None else grid_vectors.detach()
            if self.owns_input:
                # Validate every source shape BEFORE queueing any async copy_ so a
                # malformed weight or table cannot leave a partial write pending.
                t_view = t.reshape(steps, arity, cols)
                w_view = None if w is None else w.reshape(steps, arity, cols)
                if cols > self.cols:
                    raise ValueError(f"call has {cols} columns, plan holds {self.cols}")
                if (self.wrows is not None) != (w_view is not None):
                    raise ValueError("weights presence does not match plan")
                if self.cuda_kind == "a2_u8":
                    if (wc is None or gv is None
                            or tuple(wc.shape) != tuple(self.wcodes.shape)
                            or tuple(gv.shape) != tuple(self.gvecs.shape)):
                        raise ValueError("indexed table shape does not match plan")
                elif v is None or tuple(v.shape) != tuple(self.table.shape):
                    raise ValueError("table shape does not match plan")
                # A persistent plan may hold more columns than this call; the
                # batches never reach past ``cols``.
                self.tuples[:, :, :cols].copy_(t_view)
                if self.wrows is not None:
                    self.wrows[:, :, :cols].copy_(w_view)
                if self.cuda_kind == "a2_u8":
                    self.wcodes.copy_(wc)
                    self.gvecs.copy_(gv)
                else:
                    self.table.copy_(v)
            else:
                self.tuples = t.float().reshape(steps, arity, cols).contiguous().resolve_neg()
                self.wrows = (None if w is None else
                              w.float().reshape(steps, arity, cols).contiguous().resolve_neg())
                if self.cuda_kind == "a2_u8":
                    wcodes = wc.to(device=self.device, dtype=torch.uint8).contiguous()
                    if wcodes.data_ptr() % 4 != 0:
                        wcodes = wcodes.clone()
                    gvecs = gv.float().to(self.device).contiguous().resolve_neg()
                    if gvecs.data_ptr() % 8 != 0:
                        gvecs = gvecs.clone()
                    self.wcodes = wcodes
                    self.gvecs = gvecs
                    self.table = None
                else:
                    tbl = v.float().to(self.device).contiguous().resolve_neg()
                    if self.cuda_kind == "a1" and tbl.data_ptr() % 16 != 0:
                        tbl = tbl.clone()
                    self.table = tbl
                    self.wcodes = self.gvecs = None

    def one_batch(self):
        """Carry class minima through every step in one launch. Write full state costs once at the end."""
        if self.cuda_kind == "a1":
            self.cuda_ext.viterbi_a1_fused(
                self.tuples, self.wrows, self.table, self.ctl,
                self.back, self.states_buf, self.final_cost,
                self.rate, self.width, self.bbc,
            )
            return
        if self.cuda_kind == "a2_u8":
            self.cuda_ext.viterbi_a2_u8_fused(
                self.tuples, self.wrows, self.wcodes, self.gvecs, self.ctl,
                self.back, self.states_buf, self.final_cost,
                self.rate, self.width, self.bbc,
            )
            return
        kernels = _kernels()
        kernels.step[self.bgrid](
            self.cur, self.nxt, self.back, self.tuples,
            self.tuples if self.wrows is None else self.wrows, self.table,
            self.ctl, self.cols, self.steps, self.low,
            ARITY=self.arity, FAN=self.fan, RATE=self.rate,
            HAS_W=self.wrows is not None, BACK_U8=self.back_u8,
            BL=self.bbl, BC=self.bbc, BF=self.bbf,
            LOW_LE_FAN=self.low <= self.fan, SCAN_UNROLL=self.scan_unroll,
            num_warps=self.bwarps, enable_fp_fusion=False,
        )
        kernels.final[self.grid](
            self.nxt if (self.steps - 1) % 2 else self.cur, self.front_all, self.tuples,
            self.tuples if self.wrows is None else self.wrows, self.table,
            self.ctl, self.cols, self.steps - 1, self.low,
            ARITY=self.arity, FAN=self.fan, SIZE=self.size,
            HAS_W=self.wrows is not None, BL=self.bl, BC=self.bc,
            num_warps=self.warps, enable_fp_fusion=False,
        )

    def load_ctl(self, b, m):
        """Point ``ctl`` at batch ``b`` with its first ``m`` columns active.

        ``m`` is the batch's own count, or fewer on the last batch of a call
        narrower than the plan: a device fill, with no upload and no sync.
        """
        self.ctl.copy_(self.desc[b])
        if m != self.descs[b][2]:
            self.ctl[2:].fill_(m)

    def capture(self, m):
        """Warm on a side stream, then capture ``one_batch`` as one graph.

        One capture at a time, per process.  A capture is a few milliseconds
        and the replays are the long pole, so serialising the captures costs
        nothing; running them concurrently costs the graph.  Two things break
        a concurrent capture: under CUDA's default ``global`` error mode any
        CUDA call from *another* thread while a capture is open faults it (an
        allocator call from a second worker encoding its own unit is enough),
        and even ``thread_local`` mode leaves the two captures' begin/end
        bookkeeping -- ``torch.cuda.graph`` synchronises the device and empties
        the cache on entry -- to invalidate each other.  Encoder workers
        process units concurrently in one process, so the capture takes the lock
        and stays thread-local; replays, eager launches, allocations and
        stream-level syncs (``.item()``, ``.cpu()``) on the other threads
        proceed.  The lock is shared with ``encode``'s coset-trellis capture so
        a window capture and a TCQ capture cannot overlap either.  The one call
        no mode permits while a capture is open anywhere is a device-wide
        ``torch.cuda.synchronize()``: nothing in this package makes one, and a
        threaded caller must not either.  ``_capture_graph`` holds the rest.
        """
        with torch.cuda.device(self.device):
            self.load_ctl(0, m)      # the warm launch reads this call's columns only
        self.graph = _capture_graph(self, self.one_batch)

    def replay(self):
        """Run the batch on the plan's device: Triton launches on the current device and its stream."""
        with torch.cuda.device(self.device):
            if self.graph is None:
                self.one_batch()
            else:
                self.graph.replay()


def _plan_cols(cols: int, chunk: int) -> int:
    """The columns a persistent plan holds: the next power of two, or whole chunks if fewer."""
    return min(1 << (cols - 1).bit_length(), -(-cols // chunk) * chunk)


def _fit_chunk(chunk: int, plan_bytes, allowance: int) -> int:
    """The widest chunk in ``[1, chunk]`` whose plan fits ``allowance``, else the smallest plan's.

    A plan's bytes are not monotone in its chunk: ``_plan_cols`` rounds its
    columns up to whole chunks, and a narrower chunk adds descriptors.  So each
    of the at most ``WINDOW_CHUNK`` candidates is priced, widest first; a tie
    for the smallest plan goes to the wider chunk.
    """
    smallest = None
    for candidate in range(chunk, 0, -1):
        size = plan_bytes(candidate)
        if size <= allowance:
            return candidate
        if smallest is None or size < smallest[0]:
            smallest = (size, candidate)
    return smallest[1]


def _plan_for_call(*, device, rows, cols, arity, size, rate, chunk, has_weights,
                   cuda_kind=None, gvec_rows: int = 0, default_chunk: bool = False):
    """The plan this call runs on, and whether it should be captured.

    Two rules:

    * ``TESSERA_WINDOW_GRAPH=0`` is the eager loop on a per-call plan -- the
      spelling that owns nothing, so it is also the control an A/B measures
      against.
    * otherwise a shape gets a PERSISTENT plan the second time it is asked
      for (the first time at ``TESSERA_WINDOW_GRAPH=1``), so the capture is
      paid once and replayed by every call after -- which is what turns
      LDLQ's hundreds of one-batch calls from hundreds of eager step loops
      into hundreds of replays (issue #94), and a batched LDLQ's hundreds of
      wide calls from hundreds of captures into hundreds of replays
      (tessera#385).  The first call of a shape stays eager on a per-call
      plan, so a shape seen once never buys a capture it cannot use.

    The shape does not include the column count (tessera#2957).  A fractional
    rate splits each LDLQ block between two rates in widths that change from
    block to block, and a width in the key made each width a new plan, eager
    and uncaptured.  A persistent plan holds ``_plan_cols`` columns and runs
    every call at most that wide; each call loads its own batches into the
    descriptor (``_WindowPlan.load_ctl``).  A wider call drains and releases
    the plan before allocating its successor.

    There used to be a third: a call wide enough to run six batches captured
    inside itself and kept nothing.  See ``_WINDOW_GRAPH_MIN_CALLS`` for why
    that rule went.
    """
    forced = _resolve_graph()
    plans, seen = _window_maps()
    key = (device, rows, arity, size, rate, None if default_chunk else chunk,
           has_weights, cuda_kind, gvec_rows,
           _L2_BUDGET, os.environ.get(_SCAN_UNROLL_ENV, ""),
           os.environ.get(_BEST_TILE_ENV, ""))

    def fresh(owns, width, active_chunk, reserve=None):
        return _WindowPlan(device=device, rows=rows, cols=width, arity=arity,
                           size=size, rate=rate, chunk=active_chunk,
                           has_weights=has_weights, owns_input=owns,
                           cuda_kind=cuda_kind, gvec_rows=gvec_rows, reserve=reserve)

    if forced is False:
        # Ahead of the lookup on purpose: ``0`` is the eager control, and a
        # plan cached earlier under ``auto`` must not replay a graph behind it.
        return fresh(False, cols, chunk), False

    with _PLAN_BUDGET_LOCK:
        plan = plans.pop(key, None)
        if plan is not None and plan.cols >= cols:
            plans[key] = plan
            return plan, True
    if plan is not None:
        plan.drain()                 # too narrow: its successor holds this call
        plan = None                  # release old buffers BEFORE allocating successor
    else:
        count = seen.get(key, 0) + 1
        seen[key] = count
        seen.move_to_end(key)
        while len(seen) > _WINDOW_PLAN_CACHE:
            seen.popitem(last=False)
        if forced is None and count < _WINDOW_GRAPH_MIN_CALLS:
            return fresh(False, cols, chunk), False

    # Atomically size default chunks against live retained + in-flight bytes,
    # evict LRU plans if needed, and reserve this plan's bytes BEFORE any
    # allocation so concurrent first-time workers cannot double-spend budget.
    # When this thread holds no plan, a default chunk narrows to the widest whose
    # whole plan, owned inputs included, fits beside what other threads retain.
    dev_key = _device_key(device)
    steps = rows // arity
    back_row = _back_row_bytes(cuda_kind, 1 << rate, size >> rate)

    def plan_bytes(active_chunk):
        return _plan_buffers(
            device=device, rows=rows, cols=_plan_cols(cols, active_chunk), arity=arity,
            size=size, rate=rate, chunk=active_chunk, has_weights=has_weights,
            owns_input=True, cuda_kind=cuda_kind, gvec_rows=gvec_rows)[-1]

    reserved = 0
    while True:
        with _PLAN_BUDGET_LOCK:
            budget = window_chunk_bytes(device)
            retained = _retained_bytes_locked(dev_key)
            if default_chunk:
                other = max(0, retained - _thread_retained_bytes_locked(plans, dev_key))
                chunk = window_chunk(steps, size, back_row, device,
                                     budget_bytes=max(0, budget - other))
                if not plans:
                    # ``window_chunk`` prices scratch, not the inputs this plan owns.
                    chunk = _fit_chunk(chunk, plan_bytes, budget - retained)
            plan_cols = _plan_cols(cols, chunk)
            incoming = plan_bytes(chunk)
            if not plans or (len(plans) < _WINDOW_PLAN_CACHE
                             and retained + incoming <= budget):
                _INFLIGHT_BY_DEVICE[dev_key] = _INFLIGHT_BY_DEVICE.get(dev_key, 0) + incoming
                reserved = incoming
                break
            _, oldest = plans.popitem(last=False)
        oldest.drain()
        oldest = None

    # Replay can update the buffers outside the inference mode that created them.
    try:
        with torch.inference_mode(False), torch.no_grad():
            plan = fresh(True, plan_cols, chunk)
        with _PLAN_BUDGET_LOCK:
            plans[key] = plan
            _release_inflight_locked(dev_key, reserved)
            reserved = 0
        return plan, True
    finally:
        if reserved:
            with _PLAN_BUDGET_LOCK:
                _release_inflight_locked(dev_key, reserved)


def viterbi_window_fused(targets, vectors, window_bits: int, rate: int,
                         weights=None, chunk: int | None = None, want_sse: bool = True,
                         nonfinite: torch.Tensor | None = None):
    """The fused CUDA path behind ``encode.viterbi_window``.

    See the module contract for rounding and predecessor selection.
    Callers go through ``viterbi_window``; this entry point exists so the
    tests can pin the implementation. ``chunk=None`` is
    ``window_cost.window_chunk`` over the traceback this call's kernel stores.

    The machine is picked by ``_plan_for_call`` and is never the answer: a
    per-call plan and a persistent one run the same ``one_batch`` over the same
    values in the same order, and the epilogue below -- the final ``min`` over
    states, the per-chunk ``final.sum()`` and the traceback -- runs on the host
    stream either way, so the ``sse`` float is summed in the reference's order
    whichever plan produced the front.

    **The chunk loop never waits on the device.**  The reference accumulates
    ``sse += float(final.sum())`` per chunk, and ``float()`` is a host sync:
    the encoder's whole pass used to stop at every chunk for one round trip,
    which left the GPU idle for the trip and the host's next launches, ~10 %
    of a batched pass, and every call started from an empty queue.  Here the
    same fp32 ``final.sum()`` is added into a float64 device scalar in chunk
    order -- ``float(x)`` converts an fp32 exactly, and a float64 ``add_`` is
    the same IEEE addition the host loop did -- so the value read once at the
    end is the reference's float, bit for bit, and the host runs ahead of the
    device through the pass. With ``want_sse=False``, the encoder skips the
    accumulator, the chunk sums and the host read. It returns ``None`` for the cost.
    """
    require_float32_default_dtype()
    default_chunk = chunk is None
    if chunk is not None:
        chunk = require_window_chunk(chunk)
    device = targets.device
    rows, cols = targets.shape
    size, arity = vectors.shape
    steps = rows // arity
    low = size >> rate

    result = WindowCost(device, want_sse, nonfinite)
    if steps == 0 or cols == 0:
        # Empty inputs have no initial predecessor or final branch cost.
        return (torch.empty(steps, cols, dtype=torch.long, device=device),
                0.0 if want_sse else None)

    has_u8_table = isinstance(vectors, IndexedWindowTable)
    cuda_kind = _select_cuda_kind(device, window_bits, rate, arity, has_u8_table)
    if default_chunk:
        plans, _ = _window_maps()
        other_retained = max(0, _retained_bytes(device) - _thread_retained_bytes(plans, device))
        budget_bytes = (max(0, window_chunk_bytes(device) - other_retained)
                        if other_retained > 0 else None)
        chunk = window_chunk(steps, size, _back_row_bytes(cuda_kind, 1 << rate, low),
                             device, budget_bytes=budget_bytes)
    gvec_rows = 256 if cuda_kind == "a2_u8" else 0
    dense_vectors = (
        None if cuda_kind == "a2_u8"
        else (vectors.materialize(device) if has_u8_table else vectors)
    )

    plan, wants_graph = _plan_for_call(
        device=device, rows=rows, cols=cols, arity=arity, size=size, rate=rate,
        chunk=chunk, has_weights=weights is not None,
        cuda_kind=cuda_kind, gvec_rows=gvec_rows, default_chunk=default_chunk)
    active_chunk = plan.chunk
    plan.wait_previous()      # a cache hit on another stream must not overwrite
    fence = plan.owns_input   # a persistent plan fences the next cache hit
    if fence and plan.device.type == "cuda":
        # This call's stream can differ from the one that allocated the plan.
        _record_on(plan, torch.cuda.current_stream(plan.device))
    try:
        plan.bind(targets, dense_vectors, weights,
                  window_codes=vectors._window_codes if cuda_kind == "a2_u8" else None,
                  grid_vectors=vectors._grid_vectors if cuda_kind == "a2_u8" else None)
        if wants_graph and plan.graph is None:
            try:
                plan.capture(min(plan.width, cols))
            except BaseException:
                # The warm stream may still write this plan's buffers, so no later
                # call may bind them: the plan leaves the cache, on an interrupt too.
                # No cache hit can find it, so it records no fence that could
                # replace this exception.
                fence = False
                plans = _window_maps()[0]
                with _PLAN_BUDGET_LOCK:
                    plans.pop(next((key for key, cached in plans.items() if cached is plan), None), None)
                raise

        if plan.cuda_kind is None:
            import triton

            traceback_kernel = _kernels().traceback

        states = torch.empty(steps, cols, dtype=torch.long, device=device)
        b = 0
        for start in range(0, cols, active_chunk):
            n = min(active_chunk, cols - start)
            for c0 in range(0, n, plan.width):
                # A plan wider than this call has the same batches up to the call's
                # last column, where only the count shrinks.
                plan.load_ctl(b, min(plan.width, n - c0))
                b += 1
                plan.replay()

            if plan.cuda_kind is not None:
                chunk_states = states[:, start:start + n]
                chunk_states.copy_(plan.states_buf[:, :n])
                result.record(chunk_states, plan.final_cost[:n])
            else:
                # ATen's min breaks a tie on the lower index along either axis.
                final, state = plan.front_all[:n].min(dim=1)          # [n]
                tb = 128
                with torch.cuda.device(device):
                    traceback_kernel[(triton.cdiv(n, tb),)](
                        plan.back, state.to(torch.int32), states, n, cols, steps, low, start,
                        RATE=rate, SHIFT=window_bits - rate, BC=tb,
                        num_warps=4, enable_fp_fusion=False,
                    )
                result.record(states[:, start:start + n], final)
    finally:
        if fence:
            # A persistent plan outlives this call and nothing above waited on
            # the device, so even if bind/capture/replay raises partway through,
            # the next cache hit (possibly on another stream) orders itself behind
            # any async writes queued by this call.
            plan.record_done()
    return states, result.sse()
