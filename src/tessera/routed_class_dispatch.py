"""Kernel-neutral routing work intervals and two-stream class orchestration.

Kernel bindings own packed payloads, activation buffers, optional persistent
scratch, work geometry, grid/shared memory and the native launch. A payload may
cover one class or several classes. Rate profiles and absolute word offsets are
packing planes inside that payload; this module does not interpret them.
"""
from __future__ import annotations

import dataclasses
from numbers import Real
import threading
from typing import Protocol
import weakref

import torch

from .errors import GrammarError


class RoutedClassKernel(Protocol):
    """A loaded kernel binding. No model weights live in the resource registry."""

    def work_shape(self, mode: int, tokens: int, index: int, parameters: dict) -> tuple[int, int]:
        """Return superblock rows and work units per superblock, including K parts."""
        ...

    def prepare_input(self, x, a_scale, rows: int, family: str, device):
        """Return kernel-owned operands, including its zero sentinel row if needed."""
        ...

    def launch(self, mode, x, a_scale, *, index, start, end, prefix, counter,
               routing, parameters, bm, work_units, empty_scale, a_row_mode,
               mul_weight, limit, out):
        """Consume absolute bounds on the active CUDA stream; counter may be None.

        Packing planes and persistent K-part scratch belong to the binding.
        Scratch indexes absolute work units, never class-local work numbers.
        """
        ...


class RoutedWindowKernel(RoutedClassKernel, Protocol):
    """A WINDOW binding also owns the native token reduction."""

    def token_sum(self, routed: torch.Tensor, shared: torch.Tensor | None,
                  out: torch.Tensor, top_k: int) -> None:
        """Sum the expert routes for each token into out, including shared when supplied."""
        ...


def declared_route_widths(kernel, tokens, issue_order, parameters, modes=(0, 2)):
    """Return every bound-kernel width before route prefixes enter the stream DAG."""
    return tuple(dict.fromkeys(kernel.work_shape(mode, tokens, c, parameters)[0]
                              for c in issue_order for mode in modes))


def initialize_class_counter(counter: torch.Tensor, prefix: torch.Tensor,
                             start: int, work_units: int) -> None:
    """Recompute the device start from this invocation or captured replay."""
    counter.copy_(prefix[start:start + 1])
    counter.mul_(work_units)


def dispatch_class_projection(mode, x, a_scale, routing, *, parameters, starts,
        ends, issue_order, counters, resources, mul_weight, limit, a_row_mode, out):
    """Issue declared expert spans with live prefixes and a fixed stream DAG.

    Today each span is one class. The launch contract also accepts a wider span;
    grouping spans is a separate dispatcher decision, not a kernel fallback.
    The current two-stream dispatcher remains the selected production policy.
    """
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    caller = torch.cuda.current_stream(index)
    streams = resources.streams
    kernel = resources.kernel
    projection = 1 if mode == 2 else 0
    # Serialize host submission across shared ready/finished events and side streams
    # without synchronizing on the device or allocating per-call CUDA resources.
    with resources.lock:
        resources.ready.record(caller)
        for stream in streams:
            stream.wait_event(resources.ready)
        for c in issue_order:
            with torch.cuda.stream(streams[c % 2]):
                bm, work_units = kernel.work_shape(mode, routing.tokens, c, parameters)
                prefix = routing.superblocks(bm)
                counter = None if counters is None else counters[c, projection:projection + 1]
                if counter is not None:
                    initialize_class_counter(counter, prefix, starts[c], work_units)
                kernel.launch(mode, x, a_scale, index=c, start=starts[c], end=ends[c],
                    prefix=prefix, counter=counter, routing=routing, parameters=parameters,
                    bm=bm, work_units=work_units, empty_scale=resources.empty,
                    a_row_mode=a_row_mode, mul_weight=mul_weight, limit=limit, out=out)
                # A binding may request a different prefix width for a later span.
                # Each used prefix records its real consuming stream, without a host read.
                prefix.record_stream(streams[c % 2])
        for stream, finished in zip(streams, resources.finished):
            finished.record(stream)
            caller.wait_event(finished)
    for tensor in (x, a_scale, routing.offsets, routing.flat_sorted, routing.rw_sorted, out, counters, resources.empty):
        if tensor is not None:
            for stream in streams:
                tensor.record_stream(stream)


@dataclasses.dataclass(frozen=True)
class _Routing:
    offsets: torch.Tensor      # [E + 1] int32
    flat_sorted: torch.Tensor  # [P] int32
    rw_sorted: torch.Tensor    # [P] fp32
    prefixes: dict[int, torch.Tensor]  # Each declared width: [E + 1] int32
    tokens: int
    top_k: int
    # [2] int32, zeroed by a native worklist: the gate/up and down claim counters.
    claims: torch.Tensor | None = None
    _claimed: set = dataclasses.field(default_factory=set, init=False, compare=False, repr=False)

    @property
    def routes(self) -> int:
        return self.tokens * self.top_k

    def claim(self, slot: int) -> torch.Tensor:
        """Return claim counter ``slot`` for one launch.

        A launch leaves its counter past its last item, so a second launch on
        the same slot would claim nothing and write nothing. Refuse it here.
        """
        if slot in self._claimed:
            raise GrammarError(f"claim slot {slot} of this routing is spent; build a new routing per launch")
        self._claimed.add(slot)
        if self.claims is None:   # the reference tables carry none: a fresh zero counter
            return torch.zeros(1, dtype=torch.int32, device=self.offsets.device)
        return self.claims[slot:slot + 1]

    def superblocks(self, bm: int) -> torch.Tensor:
        """Return the absolute prefix for a bound-kernel superblock width."""
        try:
            return self.prefixes[bm]
        except KeyError:
            raise GrammarError(f"no {bm}-route superblock offsets for this step") from None


def _item_off(counts: torch.Tensor, bm: int) -> torch.Tensor:
    """The prefix sum of ``ceil(counts_e / bm)``: [E + 1] int32."""
    item_off = torch.zeros(counts.numel() + 1, dtype=torch.int32, device=counts.device)
    item_off[1:] = torch.cumsum((counts + (bm - 1)) // bm, 0, dtype=torch.int32)
    return item_off


def _routing_tables(expert_ids: torch.Tensor, routing_weights: torch.Tensor, experts: int,
                    device: torch.device, widths: tuple[int, ...], native=None) -> _Routing:
    """Sort the routes once and derive every declared width from the same counts.

    ``native`` returns a CUDA library with ``route_worklist``: one launch that
    builds these same tables bit for bit, plus zeroed claim counters. It is
    called for CUDA routes only, over at most the library's
    ``WORKLIST_EXPERTS_MAX`` experts (its shared-memory capacity). Other
    routes, and bindings without such a library, take the torch body below,
    which is also the parity reference.
    """
    if expert_ids.dim() != 2 or routing_weights.shape != expert_ids.shape:
        raise GrammarError("expert_ids and routing_weights must share [T, top_k]")
    if expert_ids.device != device or routing_weights.device != device:
        raise GrammarError("routing tensors must live on the compute device")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise GrammarError("expert_ids must be int32 or int64")
    tokens, top_k = (int(v) for v in expert_ids.shape)
    lib = native() if native is not None and expert_ids.is_cuda else None
    if lib is not None and experts <= lib.WORKLIST_EXPERTS_MAX:
        ints, rw_sorted = lib.route_worklist(expert_ids.resolve_neg().contiguous(),
            routing_weights.resolve_neg().contiguous(), experts, list(widths))
        routes, row = tokens * top_k, experts + 1
        tables = ints[row + routes:-2].view(len(widths), row)
        return _Routing(offsets=ints[:row], flat_sorted=ints[row:row + routes], rw_sorted=rw_sorted,
                        prefixes=dict(zip(widths, tables.unbind())), tokens=tokens, top_k=top_k,
                        claims=ints[-2:])
    ids = expert_ids.reshape(-1).to(torch.int64)
    counts = torch.zeros(experts, dtype=torch.int32, device=device)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    offsets = torch.zeros(experts + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.cumsum(counts, 0, dtype=torch.int32)
    order = torch.argsort(ids, stable=True)
    flat_sorted = order.to(torch.int32).contiguous()
    rw_sorted = routing_weights.reshape(-1).to(torch.float32)[order].contiguous()
    prefixes = {bm: _item_off(counts, bm) for bm in widths}
    return _Routing(offsets=offsets, flat_sorted=flat_sorted, rw_sorted=rw_sorted,
                    prefixes=prefixes, tokens=tokens, top_k=top_k)


# Superblock widths of the RDNA route prefix plane, in row order.
RDNA_ROUTE_WIDTHS = (8, 16, 32, 64)
# topk_route_pack scoring codes and its largest top_k.
RDNA_ROUTE_SCORES = {"sigmoid": 0, "softmax": 1}
RDNA_ROUTE_MAX_TOP_K = 16


def _rdna_route_planes(expert_ids, routing_weights, experts, expert_inverse=None):
    """Return offsets, flat_sorted, rw_sorted, prefixes [4, E + 1], valid and peak.

    ``expert_inverse`` [E] maps each expert ID to its storage ID. Out-of-range IDs and storage
    IDs count in a sentinel bin, so they never reach scatter_add_. Peak is -1 when one occurs.
    """
    bad = (expert_ids < 0) | (expert_ids >= experts)
    ids = expert_ids
    if expert_inverse is not None:
        ids = expert_inverse.long()[expert_ids.long().clamp(0, experts - 1)]
        bad |= (ids < 0) | (ids >= experts)
    index = _routing_tables(ids.masked_fill(bad, experts), routing_weights, experts + 1, ids.device, ())
    offsets = index.offsets[:-1]
    counts = offsets.diff().long()  # int64 keeps ceil(count / 64) exact near INT32_MAX routes.
    valid = offsets[-1] == index.routes
    prefixes = torch.stack([_item_off(counts, bm) for bm in RDNA_ROUTE_WIDTHS])
    return offsets, index.flat_sorted, index.rw_sorted, prefixes, valid, torch.where(valid, counts.max(), -1)


def _rdna_topk_route_planes(router_logits, *, top_k, scoring_func="sigmoid", renormalize=True,
                            routed_scaling_factor=1.0, bias=None, expert_inverse=None):
    """Return the _rdna_route_planes tables of each token's top_k experts, as topk_route_pack does.

    FP32 scores: sigmoid is 1 / (1 + exp(-x)). Softmax is exp(x - max) / sum, where lane l sums
    experts l, l + 32, ... in order and the 32 lane sums fold by xor 16, 8, 4, 2, 1. Bias is added
    for selection only. Selection takes a number over NaN, a larger score, then the lower expert
    (+0 equals -0). The chosen scores sum in rank order for renormalization; then the scale applies.
    """
    x = router_logits.float()
    tokens, experts = x.shape
    if scoring_func == "softmax":
        ex = torch.exp(x - x.amax(1, keepdim=True))
        part = torch.nn.functional.pad(ex, (0, -experts % 32)).reshape(tokens, (experts + 31) // 32, 32)
        denom = torch.zeros(tokens, 32, dtype=torch.float32, device=x.device)
        for chunk in part.unbind(1):
            denom = denom + chunk
        for d in (16, 8, 4, 2, 1):
            denom = denom + denom[:, torch.arange(32, device=x.device) ^ d]
        scores = ex / denom[:, :1]
    else:
        scores = 1 / (1 + torch.exp(-x))
    select = scores if bias is None else scores + bias.float()
    bits = select.masked_fill(select == 0, 0).view(torch.int32).long() & 0xFFFFFFFF
    order = torch.where(select.isnan(), 1, torch.where(bits >= 2**31, bits ^ 0xFFFFFFFF, bits | 2**31))
    key = (order - 2**31) * 2**32 + (2**32 - 1 - torch.arange(experts, device=x.device))
    ids = key.topk(top_k, 1).indices
    chosen = scores.gather(1, ids)
    weights = chosen
    if renormalize:
        total = torch.zeros(tokens, dtype=torch.float32, device=x.device)
        for column in chosen.unbind(1):
            total = total + column
        weights = chosen / total[:, None]
    if routed_scaling_factor != 1:
        weights = weights * torch.tensor(routed_scaling_factor, dtype=torch.float32)
    return _rdna_route_planes(ids, weights, experts, expert_inverse)


def _check_rdna_inverse(expert_inverse, experts, device):
    if expert_inverse is not None and (not isinstance(expert_inverse, torch.Tensor) or expert_inverse.shape != (experts,) or expert_inverse.dtype != torch.int32
                                       or expert_inverse.device != device):
        raise GrammarError(f"expert_inverse must be int32 [{experts}] on the routing device")


def _rdna_routing(x, planes, experts, widths, top_k, checked, message) -> _Routing:
    """Keep each declared width that the largest live expert needs.

    CPU routes and eager CUDA routes above 16 read the peak once and raise a named GrammarError.
    Captured and short CUDA routes size widths from the route count, so a captured launch keeps
    its kernel when the IDs change; they check IDs with _assert_async unless they are ``checked``.
    """
    offsets, flat_sorted, rw_sorted, prefixes, valid, peak = planes
    tokens = int(x.shape[0])
    capturing = False
    if x.is_cuda and tokens * top_k > 16:
        if x.device.type == "cuda":
            with torch.cuda.device(x.device):
                capturing = torch.cuda.is_current_stream_capturing()
        else:
            capturing = torch.cuda.is_current_stream_capturing()
    if x.is_cuda and (tokens * top_k <= 16 or capturing):
        if not checked:
            torch._assert_async(valid, message)
        peak = (tokens * top_k + experts - 1) // experts
    else:
        peak = int(peak.item())
        if peak < 0:
            raise GrammarError(message)
    planes = dict(zip(RDNA_ROUTE_WIDTHS, prefixes.unbind(0)))
    kept = {bm: planes[bm] for bm in widths if (peak <= 8 if bm == 8 else bm == 16 or peak > bm // 2)}
    return _Routing(offsets=offsets, flat_sorted=flat_sorted, rw_sorted=rw_sorted,
                    prefixes=kept, tokens=tokens, top_k=top_k)


def rdna_route(expert_ids, routing_weights, experts: int, widths: tuple[int, ...], load=None, *,
               expert_inverse=None) -> _Routing:
    """Sort the routes once and keep each declared width that the largest live expert needs.

    ``expert_inverse`` [E] int32 maps each expert ID to its storage ID inside the sort.
    On ROCm, ``load`` returns the binding whose ``route_pack`` builds every table in one launch.
    The IDs come from the caller, so they are always checked (see _rdna_routing).
    """
    if (expert_ids.dim() != 2 or expert_ids.shape[1] < 1 or routing_weights.shape != expert_ids.shape
            or expert_ids.numel() > 2**31 - 1):
        raise GrammarError("expert_ids and routing_weights must share [tokens, positive top_k] "
                           "with at most INT32_MAX routes")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise GrammarError("expert_ids must be int32 or int64")
    if not routing_weights.is_floating_point():
        raise GrammarError("routing_weights must be floating point")
    if routing_weights.device != expert_ids.device:
        raise GrammarError("expert_ids and routing_weights must share a device")
    _check_rdna_inverse(expert_inverse, experts, expert_ids.device)
    inverse = None if expert_inverse is None else expert_inverse.contiguous().resolve_neg()
    planes = _rdna_route_planes
    if (load is not None and torch.version.hip and expert_ids.device.type == "cuda"
            and routing_weights.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        native = load(expert_ids)
        if experts <= native.route_pack_max_experts:
            planes = native.route_pack
    args = (expert_ids.contiguous().resolve_neg(), routing_weights.contiguous().resolve_neg(), experts)
    tables = planes(*args) if inverse is None else planes(*args, inverse)
    message = f"RDNA expert_ids must satisfy 0 <= expert_ids < {experts}"
    if inverse is not None:
        message += f" and 0 <= expert_inverse[expert_ids] < {experts}"
    return _rdna_routing(expert_ids, tables, experts, widths, int(expert_ids.shape[1]), False, message)


def validate_rdna_topk_args(router_logits, *, top_k, scoring_func="sigmoid", renormalize=True,
                            routed_scaling_factor=1.0, bias=None, expert_inverse=None):
    """Check routing metadata without reading tensor data or allocating storage."""
    if (not isinstance(router_logits, torch.Tensor) or router_logits.ndim != 2 or router_logits.shape[1] < 1
            or router_logits.dtype not in (torch.float32, torch.bfloat16, torch.float16)):
        raise GrammarError("router_logits must be FP32, BF16 or FP16 [tokens, positive experts]")
    tokens, experts = router_logits.shape
    if type(top_k) is not int or not 1 <= top_k <= min(experts, RDNA_ROUTE_MAX_TOP_K) or tokens * top_k > 2**31 - 1:
        raise GrammarError(f"top_k must be an int in [1, min(experts, {RDNA_ROUTE_MAX_TOP_K})] "
                           "with at most INT32_MAX routes")
    if not isinstance(scoring_func, str) or scoring_func not in RDNA_ROUTE_SCORES:
        raise GrammarError(f"scoring_func must be one of {sorted(RDNA_ROUTE_SCORES)}")
    if type(renormalize) is not bool:
        raise GrammarError("renormalize must be a bool")
    fp32_max = torch.finfo(torch.float32).max
    if (isinstance(routed_scaling_factor, bool) or not isinstance(routed_scaling_factor, Real)
            or not -fp32_max <= routed_scaling_factor <= fp32_max):
        raise GrammarError("routed_scaling_factor must be a finite FP32 number")
    if bias is not None and (not isinstance(bias, torch.Tensor) or bias.shape != (experts,)
                             or bias.dtype != torch.float32 or bias.device != router_logits.device):
        raise GrammarError(f"bias must be FP32 [{experts}] on the router_logits device")
    _check_rdna_inverse(expert_inverse, experts, router_logits.device)


def rdna_topk_route(router_logits, widths: tuple[int, ...], *, top_k: int, scoring_func="sigmoid",
                    renormalize=True, routed_scaling_factor=1.0, bias=None, expert_inverse=None,
                    load=None) -> _Routing:
    """Route each token of router_logits [T, E] to its top_k experts and sort the routes.

    On ROCm, ``load`` returns the binding whose ``topk_route_pack`` does both in one launch.
    Selected IDs lie in [0, E), so no ID check runs unless an ``expert_inverse`` is supplied.
    """
    validate_rdna_topk_args(router_logits, top_k=top_k, scoring_func=scoring_func, renormalize=renormalize,
                            routed_scaling_factor=routed_scaling_factor, bias=bias, expert_inverse=expert_inverse)
    experts = router_logits.shape[1]
    inverse = None if expert_inverse is None else expert_inverse.contiguous().resolve_neg()
    logits = router_logits.contiguous().resolve_neg()
    options = dict(renormalize=renormalize, routed_scaling_factor=float(routed_scaling_factor),
                   bias=None if bias is None else bias.contiguous().resolve_neg(), expert_inverse=inverse)
    tables = None
    if load is not None and torch.version.hip and logits.device.type == "cuda":
        native = load(router_logits)
        if experts <= native.route_pack_max_experts:
            tables = native.topk_route_pack(logits, top_k, RDNA_ROUTE_SCORES[scoring_func], **options)
    if tables is None:
        tables = _rdna_topk_route_planes(logits, top_k=top_k, scoring_func=scoring_func, **options)
    message = f"RDNA expert_inverse must map every expert into [0, {experts})"
    return _rdna_routing(router_logits, tables, experts, widths, top_k, inverse is None, message)


@dataclasses.dataclass(frozen=True)
class _DispatchResources:
    streams: tuple
    ready: object
    finished: tuple
    empty: torch.Tensor
    kernel: RoutedClassKernel
    lock: object = dataclasses.field(default_factory=threading.Lock, compare=False, repr=False)


# The registry holds no weights or adapters. The adapter owns these resources.
_dispatch_resources = weakref.WeakValueDictionary()


def _make_dispatch_resources(device: torch.device, kernel: RoutedClassKernel) -> _DispatchResources:
    resources = _DispatchResources(
        streams=tuple(torch.cuda.Stream(device=device) for _ in range(2)),
        ready=torch.cuda.Event(), finished=tuple(torch.cuda.Event() for _ in range(2)),
        empty=torch.empty(0, dtype=torch.float32, device=device), kernel=kernel)
    # CUDA creates event handles at the first record. Create them at load,
    # before graph capture or a timed forward uses this adapter.
    caller = torch.cuda.current_stream(device)
    resources.ready.record(caller)
    for stream, finished in zip(resources.streams, resources.finished):
        stream.wait_event(resources.ready)
        finished.record(stream)
        caller.wait_event(finished)
    return resources


def _retain_dispatch_resources(resources: _DispatchResources) -> str:
    key = str(id(resources))
    _dispatch_resources[key] = resources
    return key


def resolve_dispatch_resources(key: str) -> _DispatchResources:
    resources = _dispatch_resources.get(key)
    if resources is None:
        raise GrammarError("the routed dispatcher resource owner no longer exists")
    return resources
