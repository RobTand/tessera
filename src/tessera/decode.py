"""The Tessera decoder: replay to nibbles, then materialise native NVFP4.

The decoder is not a GEMM.  S6 says it plainly -- "A materialized
compressed-tensors artifact pads the <=3-bit information into legal 4-bit
nibbles (any code is legal), so CT bytes are 4.5-class while carrying EN
information" -- so decoding is a **materialisation** into the standard NVFP4
layout, and the matmul afterwards is stock ``cutlass_scaled_fp4_mm`` on native
tensor cores.  No custom kernel, which is the entire reason the artifact is
servable by a runtime that has never heard of Tessera.

That is also why the format's stored size and its resident size differ, and S7
names both: the *selected-prefix* bytes are what a sub-4 claim may attach to,
while *expanded-resident* is ~4.5.  Reporting one as the other in either
direction would be dishonest, so the two are separate quantities here too.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
import warnings
import weakref
from operator import index

import torch

from ._encode_tables import (
    EncodedUnit,
    _subset_table,
    e2m1_value_table,
    grid_value_table,
    require_memory,
)
from . import native_wire
from .alphabet import AnchorForest, PayloadGrid, grid_digest, require_hardware_byte_grid
from .errors import GrammarError
from .grammar import require_column_groups, require_release_counts
from .manifest import BodyKind, RotationState, ScalePlaneKind
from .shared_candidate import COMPONENT_NAMES, validate_pricing
from .trellis import SUBSET_COUNT, ConvCode, TCQ, _ODS_GENERATORS, require_body_super_symbols  # noqa: F401
from .trellis import ConvCode as _ConvCode

__all__ = [
    "release_order",
    "replay_body",
    "decode_codes",
    "unpack_mxfp4",
    "decode_codes_mixed",
    "dequantize",
    "materialize_nvfp4",
    "materialize_bf16",
    "reconstruct_unit",
    "require_untransformed",
    "unit_half_scales",
    "fusion_fallbacks",
    "replay_table_bytes",
    "replay_table_spec",
    "replay_resident_observation",
]


#: How many distinct values one element of the fused chains can carry.  The
#: chains run over ``uint8`` end to end -- that is the bandwidth choice the
#: fusion is worth -- so it is the dtype that states the bound, not a literal.
_BYTE_VALUES = torch.iinfo(torch.uint8).max + 1


def _byte_chain_overflow(**cardinalities: int) -> "str | None":
    """The first named quantity that does not fit a byte, or ``None``.

    The compiled replay and decode chains cast their inputs to ``uint8`` and
    index with them, so every quantity they carry has to have at most
    ``_BYTE_VALUES`` distinct values.  A cast that wraps does not raise: it
    decodes to a plausible wrong weight, which is why the guard is stated over
    the quantities themselves rather than over a rate that bounds one of them.

    The four the callers pass, and what each bounds:

    - ``body_words`` -- ``2^rate``.  A body word at span 1 is the select bit
      at position ``rate - 1`` over a ``rate - 1``-bit point field.
    - ``anchors`` -- ``subsets.numel()`` = ``2^(rate+1)``.  This is the tight
      one, and the one the old ``rate <= 8`` spelling missed by a factor of
      two: at rate 8 the body still fits and the anchor plane runs to 511.
    - ``states`` -- ``2^memory``.  ``_conv_state_stream`` builds the register
      by shifting the ``uint8`` select stream, so the register is a byte too.
    - ``completions`` -- ``reachable.shape[1]`` = ``2^level``, the width the
      truncated completion word indexes.
    """
    for name, values in cardinalities.items():
        if values > _BYTE_VALUES:
            return f"{name}={values}"
    return None


def _replay_core(
    body: torch.Tensor,
    subsets_flat: torch.Tensor,
    table_sub_flat: torch.Tensor,
    shift: int,
    mask: int,
    memory: int,
    points: int,
    init: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Body bits -> anchor indices, as one fusable elementwise chain.

    Every tensor here is uint8 and every operation is elementwise or a lookup
    into a 128-entry table, so the whole replay is a single pass over the data
    that ``torch.compile`` fuses into one kernel.  Written unfused over int64 it
    was ~15 passes at eight bytes per three bits of payload, and that -- not the
    trellis -- was the load-time cost.

    The window is built by *doubling*, a 2k-bit window from two k-bit ones,
    rather than by ORing in one lagged bit at a time: depth log2(memory) instead
    of memory.  That matters less once fused, but it is what keeps the eager
    fallback tolerable on a machine with no inductor.
    """
    select = (body >> shift) & 1
    point = body & mask
    subset = _window_subset(select, table_sub_flat, memory, init)
    return subsets_flat[subset.int() * points + point.int()]


def _conv_state_stream(
    select: torch.Tensor, memory: int, init: "torch.Tensor | None" = None
) -> torch.Tensor:
    """The convolutional register **before** each step, from the select bits.

    ``ConvCode.step`` is ``(bit << memory) | state`` right-shifted, a pure
    shift register, so ``state_t = sum_{k=1..memory} select_{t-k} << (memory -
    k)``: the newest bit sits at the top.  That makes the state a windowed
    function of the stream with O(1) depth rather than a walk down the column.

    ``init`` is ``state_0`` -- the register a **shard** inherits from the rows
    its parent holds above it (``slicing.slice_unit``).  Only the first
    ``memory`` steps can still see it, and the correction is a *right* shift,
    because a select bit that was ``memory - m`` bits from the top at step 0 is
    ``memory - m - t`` bits from the top at step t:

        state_t |= init >> t      for t < memory

    ``None`` is the pinned zero start every whole unit has, and then this is
    byte for byte the replay it always was.
    """

    def lagged(value: torch.Tensor, rows_back: int) -> torch.Tensor:
        out = torch.zeros_like(value)
        out[rows_back:] = value[:-rows_back]
        return out

    window = {1: select}
    while max(window) * 2 <= memory:
        width = max(window)
        window[width * 2] = (window[width] << width) | lagged(window[width], width)
    packed, held = None, 0
    for width in sorted(window, reverse=True):
        if not memory >> (width.bit_length() - 1) & 1:
            continue
        if packed is None:
            packed, held = window[width], width
        else:
            packed = (packed << width) | lagged(window[width], held)
            held += width
    state = lagged(packed, 1)
    if init is None:
        return state
    taps = min(memory, state.shape[0])
    start = init.reshape(1, -1).to(state.dtype)
    shifts = torch.arange(taps, device=state.device, dtype=state.dtype).reshape(taps, 1)
    head = state[:taps] | (start >> shifts)
    return torch.cat([head, state[taps:]], dim=0)


def _window_subset(
    select: torch.Tensor,
    table_sub_flat: torch.Tensor,
    memory: int,
    init: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Select bits ``[T, cols]`` -> the code's output subset per step.

    Shared by the per-position replay and the span-L replay, whose select
    stream is one bit per super-symbol.  ``init`` is the shard's start state.
    """
    state = _conv_state_stream(select, memory, init)
    return table_sub_flat[(select.int() << memory) + state.int()]


def _replay_span(
    body: torch.Tensor,
    subsets: torch.Tensor,
    table_sub: torch.Tensor,
    memory: int,
    span: int,
    init: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Span-L replay: one select bit per super-symbol, stored labels, points.

    Position 0 of a super-symbol carries ``[select | point]``; positions
    ``1..L-1`` carry ``[label | point]``.  The code's output for the select
    bit is the super-label; position 0's subset is the super-label minus the
    stored labels mod 4 (``trellis.py``).  When the body and state register fit
    in a byte (``memory <= 8`` and ``body.dtype == torch.uint8``), the shift
    register runs in ``uint8`` just like :func:`_replay_core`.
    """
    steps, cols = body.shape
    points = subsets.shape[1]
    shift = points.bit_length() - 1
    mask = (1 << shift) - 1
    supers = steps // span
    if body.dtype == torch.uint8 and memory <= 8:
        fields_u8 = body.reshape(supers, span, cols)
        select = (fields_u8[:, 0] >> shift) & 1
        stored = ((fields_u8[:, 1:] >> shift) & (SUBSET_COUNT - 1)).long()
        point = (fields_u8 & mask).long()
    else:
        fields = body.long().reshape(supers, span, cols)
        select = (fields[:, 0] >> shift) & 1                    # [T, cols]
        stored = (fields[:, 1:] >> shift) & (SUBSET_COUNT - 1)  # [T, L-1, cols]
        point = fields & mask                                   # [T, L, cols]
    super_label = _window_subset(select, table_sub.reshape(-1), memory, init).long()
    if span == 2:
        first = (super_label - stored[:, 0]) & (SUBSET_COUNT - 1)
    else:
        first = (super_label - stored.sum(dim=1)) & (SUBSET_COUNT - 1)
    labels = torch.cat([first.unsqueeze(1), stored], dim=1)     # [T, L, cols]
    return subsets[labels, point].reshape(steps, cols)


def _decode_core(
    body: torch.Tensor,
    subsets_flat: torch.Tensor,
    table_sub_flat: torch.Tensor,
    reach_flat: torch.Tensor,
    completion: torch.Tensor,
    shift: int,
    mask: int,
    memory: int,
    points: int,
    width: int,
    init: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Body bits + completion bits -> E2M1 nibbles, in one fused pass.

    Stopping at the anchor index and doing the completion lookup outside cost
    more than the replay did: the anchor plane is a full-size tensor that only
    exists to be indexed once.  Fused, it never materialises, and the decoder's
    whole output is a uint8 nibble per position.
    """
    anchor = _replay_core(
        body, subsets_flat, table_sub_flat, shift, mask, memory, points, init
    )
    return reach_flat[anchor.int() * width + completion.int()]


#: Set to "0" to force the eager decode chains.  Read per call, not once per
#: process: the read used to sit inside the ``lru_cache`` below, so the first
#: caller in a process decided for every later one and anybody who set the
#: variable afterwards silently got the earlier answer.  The two tests that
#: toggle it only ever passed because they call ``cache_clear()`` by hand
#: around the toggle, which is a workaround for this defect rather than a
#: property of the knob.
_FUSED_REPLAY_ENV = "TESSERA_FUSED_REPLAY"


def _fusion_enabled() -> bool:
    """Whether the compiled decode chains may be used, as the environment
    says *now*.  One dict lookup; the compile itself is still cached."""
    return os.environ.get(_FUSED_REPLAY_ENV, "1") != "0"


@functools.lru_cache(maxsize=2)
def _compiled(function):
    """``function`` under inductor, or ``None`` if that is refused.

    ``dynamic=True`` because a model presents hundreds of Linear shapes and a
    recompile for each would cost more than the fusion saves.  Cached on the
    function, which is what is expensive; whether to *use* it is
    ``_fusion_enabled``'s question and is asked every call.
    """
    try:
        return torch.compile(function, dynamic=True)
    except Exception:  # pragma: no cover - no inductor, no fusion, still correct
        return None


def _fused_decode():
    """``_decode_core`` fused, or ``None``.  See ``_fused_replay``."""
    return _compiled(_decode_core) if _fusion_enabled() else None


def _fused_replay():
    """``_replay_core`` fused into one kernel, or ``None`` if that is refused.

    ``TESSERA_FUSED_REPLAY=0`` forces the eager path: the two must agree
    bit-for-bit, and a test asserts they do.
    """
    return _compiled(_replay_core) if _fusion_enabled() else None


#: How many times each compiled decode chain raised and was answered by its
#: eager equivalent, this process.  Falling back is correct -- the eager path
#: is the same function and a test pins them bit-for-bit -- so it is not a
#: gate and must never become one.  But a permanently broken fusion and a
#: working one produced identical output and identical silence, which makes
#: the fused path's speed claim unfalsifiable from inside the process that
#: lost it.  A counter and the first exception are what tell them apart.
_FUSION_FALLBACKS: "dict[str, int]" = {}
#: The last exception each chain fell back on, kept for the same reason.
_FUSION_LAST_ERROR: "dict[str, BaseException]" = {}


def fusion_fallbacks() -> "dict[str, tuple[int, str]]":
    """Per chain, how often it fell back and what the last exception was.

    Empty is the healthy reading: either every compiled call succeeded or
    fusion was never asked for.
    """
    return {
        chain: (count, repr(_FUSION_LAST_ERROR[chain]))
        for chain, count in _FUSION_FALLBACKS.items()
    }


def _run_fused(run, args, chain: str):
    """The compiled chain's result, or ``None`` having recorded the fall back.

    ``None`` is unambiguous: every chain returns a tensor.  The first fall
    back of each chain warns once, because the interesting case is the one
    that happens on call one and then on every call after it.
    """
    try:
        return run(*args)
    except Exception as exc:
        first = chain not in _FUSION_FALLBACKS
        _FUSION_FALLBACKS[chain] = _FUSION_FALLBACKS.get(chain, 0) + 1
        _FUSION_LAST_ERROR[chain] = exc
        if first:
            warnings.warn(
                f"the compiled {chain!r} decode chain raised and the eager "
                f"path answered instead: {exc!r}. The decoded bytes are "
                f"unaffected; the fused path's speed claim is. Counted in "
                f"tessera.decode.fusion_fallbacks().",
                RuntimeWarning,
                stacklevel=3,
            )
        return None


# Weak observation index: never retains tensors or changes cache lifetime.
# More than one live generation under one identity is deliberately ambiguous.
_replay_resident_entries: dict[tuple[str, str], list[tuple[weakref.ReferenceType[torch.Tensor], ...]]] = {}
_replay_table_ready: dict[int, tuple[weakref.ReferenceType[torch.Tensor], torch.cuda.Event]] = {}
_replay_resident_lock = threading.RLock()


def _replay_group_id(forest: AnchorForest, code: ConvCode) -> str:
    payload = {"grid_digest": grid_digest(forest.grid), "rate": forest.rate,
               "blocks": forest.blocks, "memory": code.memory, "generators": code.generators}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _table_components(tables: tuple[torch.Tensor, ...]) -> list[dict]:
    return [{"name": name, "shape": list(table.shape), "dtype": str(table.dtype).removeprefix("torch."),
             "layout": "contiguous" if table.is_contiguous() else "noncontiguous",
             "bytes": table.numel() * table.element_size()}
            for name, table in zip(COMPONENT_NAMES, tables, strict=True)]


def replay_table_spec(forest: AnchorForest, code: ConvCode) -> dict:
    """Artifact identity plus exact components, measured with the CPU builder."""
    return {"group_id": _replay_group_id(forest, code),
            "components": _table_components(_replay_tables(forest, code, "cpu"))}


def replay_resident_observation(pricing: dict, *, device: str | torch.device, rank: int) -> dict:
    """Observe existing live generations only; never fill or refresh the cache.

    The worker joins these physical extents to allocation history at ready.
    This index is not ownership proof by itself and an evicted-but-still-live
    generation makes a group ambiguous rather than being deduplicated by key.
    """
    validate_pricing(pricing)
    target = torch.device(device)
    groups = []
    for group in pricing["groups"]:
        with _replay_resident_lock:
            entries = list(_replay_resident_entries.get((group["group_id"], str(target)), []))
        live = []
        for entry in entries:
            tensors = tuple(ref() for ref in entry)
            if all(t is not None for t in tensors):
                live.append(tuple(t for t in tensors if t is not None))
        if len(live) != 1:
            raise ValueError("shared-candidate: missing or ambiguous live replay-table generation")
        tables = live[0]
        if _table_components(tables) != group["components"]:
            raise ValueError("shared-candidate: live components differ from artifact")
        storages = []
        for component, table in zip(group["components"], tables, strict=True):
            storage = table.untyped_storage()
            if table.storage_offset() != 0 or storage.nbytes() != component["bytes"]:
                raise ValueError("shared-candidate: aliased/non-exact table storage")
            storages.append(dict(component, address=storage.data_ptr()))
        groups.append({"group_id": group["group_id"], "members": list(group["members"]), "components": storages})
    if type(rank) is not int or rank < 0:
        raise ValueError("shared-candidate: rank must be a non-negative integer")
    return {"pricing": pricing, "process_id": os.getpid(), "rank": rank,
            "device_type": target.type, "device_id": target.index if target.index is not None else 0,
            "groups": groups}


@functools.lru_cache(maxsize=32)
def _replay_tables(
    forest: AnchorForest, code: ConvCode, device: str
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """Trellis tables memoized by ``(forest, code, device)``, not by unit.

    Calls hitting the same retained cache entry share its physical tensors.
    Eviction can rebuild an entry, so key equality alone does not prove one
    allocation across arbitrary lifetimes or ranks. The weak observation index
    exposes live storages without retaining them; only a qualified startup join
    admits the explicit shared-candidate pricing contract. Legacy prices remain
    conservative per unit.
    """
    with torch.inference_mode(False), torch.no_grad():
        subsets = _subset_table(TCQ(forest, code), device)
        next_rows = [[0] * code.states, [0] * code.states]
        sub_rows = [[0] * code.states, [0] * code.states]
        for value in range(code.states):
            for bit in (0, 1):
                nxt, sub = code.step(value, bit)
                next_rows[bit][value] = nxt
                sub_rows[bit][value] = sub
        table_next = torch.tensor(next_rows, dtype=torch.long, device=device)
        table_sub = torch.tensor(sub_rows, dtype=torch.long, device=device)
        ready = None
        if subsets.is_cuda:
            with torch.cuda.device(subsets.device):
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(subsets.device))
    tables = (subsets, table_next, table_sub)
    group_key = (_replay_group_id(forest, code), str(subsets.device))
    with _replay_resident_lock:
        for tid in list(_replay_table_ready):
            if _replay_table_ready[tid][0]() is None:
                del _replay_table_ready[tid]
        if ready is not None:
            _replay_table_ready[id(table_sub)] = (weakref.ref(table_sub), ready)
        for key in list(_replay_resident_entries):
            retained = [entry for entry in _replay_resident_entries[key] if all(ref() is not None for ref in entry)]
            if retained:
                _replay_resident_entries[key] = retained
            else:
                del _replay_resident_entries[key]
        _replay_resident_entries.setdefault(group_key, []).append(tuple(weakref.ref(t) for t in tables))
    return tables


def replay_table_bytes(forest: AnchorForest, code: ConvCode) -> int:
    """Resident bytes of the memoised trellis tables for one ``(forest, code)``.

    The serving NVFP4 load path builds its select plane through
    ``lane_planes`` builders that all bottom out in :func:`_replay_tables`
    (itself via ``_encode_tables._subset_table``): one ``[4, points]`` int64 subset
    table and two ``[2, states]`` int64 transition tables, retained by the
    bounded process-local ``lru_cache`` above until eviction.  The
    full-engine ledger therefore charges them to the unit whose load prepared
    them (tessera#557: 2048 + 1024 + 1024 B on the capture's one NVFP4 unit),
    and the export manifest prices them beside the module's own planes so the
    dense startup check's exact per-unit equality can close.

    Measured from the builders on ``"cpu"`` rather than restated: the shapes
    are a function of the trellis alone, never of the device, so this is the
    same bytes the load pins on CUDA.  The sharing bound travels with the
    caller: the cache is per process, so per-module pricing is exact exactly
    when the module's trellises are prepared once in the serve -- one NVFP4
    unit per trellis, which holds on every attested capture -- and a serve
    that shares one trellis across modules refuses the check by exact
    inequality (fail closed). An artifact can opt into the additive shared
    pricing block, which requires a qualified live-allocation witness; legacy
    receipts are never reinterpreted.
    """
    subsets, table_next, table_sub = _replay_tables(forest, code, "cpu")
    return sum(table.numel() * table.element_size()
               for table in (subsets, table_next, table_sub))


@functools.lru_cache(maxsize=64)
def _is_shift_register_code(code: ConvCode) -> bool:
    """Whether ``code.step(state, bit)`` is a pure shift register ``(bit << (m-1)) | (state >> 1)``."""
    top = 1 << (code.memory - 1)
    for value in range(code.states):
        half = value >> 1
        if code.step(value, 0)[0] != half or code.step(value, 1)[0] != (half | top):
            return False
    return True


def _constant_stride_slice(indices: list[int]) -> "slice | None":
    if not indices:
        return slice(0, 0)
    if len(indices) == 1:
        return slice(indices[0], indices[0] + 1, 1)
    step = indices[1] - indices[0]
    if step > 0 and all(indices[k + 1] - indices[k] == step for k in range(1, len(indices) - 1)):
        return slice(indices[0], indices[-1] + step, step)
    return None


@functools.lru_cache(maxsize=64)
def _rate_columns_entry(
    rates: "tuple[int, ...]", device_str: str
) -> "tuple[tuple[tuple[int, slice | torch.Tensor], ...], torch.cuda.Event | None]":
    if not rates:
        return (), None
    present = sorted(set(rates))
    if len(present) == 1:
        return ((present[0], slice(None)),), None
    by_rate: dict[int, list[int]] = {r: [] for r in present}
    for idx, rate in enumerate(rates):
        by_rate[rate].append(idx)
    device = torch.device(device_str)
    out: list[tuple[int, slice | torch.Tensor]] = []
    has_cuda_tensor = False
    with torch.inference_mode(False), torch.no_grad():
        for rate in present:
            listed = by_rate[rate]
            slc = _constant_stride_slice(listed)
            if slc is not None:
                out.append((rate, slc))
            else:
                out.append((rate, torch.tensor(listed, dtype=torch.long, device=device)))
                has_cuda_tensor = has_cuda_tensor or device.type == "cuda"
        ready = None
        if has_cuda_tensor:
            with torch.cuda.device(device):
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(device))
    return tuple(out), ready


def _canonical_device_str(dev: torch.device) -> str:
    return (f"cuda:{torch.cuda.current_device()}"
            if dev.type == "cuda" and dev.index is None else str(dev))


def _record_cached_cuda_ready(
    ready: "torch.cuda.Event | None", dev: torch.device, tensors
) -> None:
    if ready is None:
        return
    stream = torch.cuda.current_stream(dev)
    if not ready.query():
        stream.wait_event(ready)
    for tensor in tensors:
        tensor.record_stream(stream)


def _rate_columns(
    rates: "tuple[int, ...]", device: torch.device | str
) -> "tuple[tuple[int, slice | torch.Tensor], ...]":
    """Partition ``rates`` into ``(rate, selector)`` pairs without device-to-host syncs.

    Uniform-rate schedules map to ``slice(None)`` and constant-stride mixed
    schedules map to a ``slice``; irregular schedules cache their ``int64``
    index tensors under ``inference_mode(False)`` with stream-order tracking.
    """
    dev = torch.device(device)
    groups, ready = _rate_columns_entry(tuple(rates), _canonical_device_str(dev))
    _record_cached_cuda_ready(
        ready, dev, (sel for _, sel in groups if isinstance(sel, torch.Tensor))
    )
    return groups


@functools.lru_cache(maxsize=64)
def _forest_blocks_entry(
    forest: AnchorForest, device_str: str, dtype: torch.dtype
) -> "tuple[torch.Tensor, torch.cuda.Event | None]":
    dev = torch.device(device_str)
    with torch.inference_mode(False), torch.no_grad():
        blocks = torch.tensor(forest.blocks, device=dev, dtype=dtype)
        ready = None
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(dev))
        return blocks, ready


def _forest_blocks_tensor(
    forest: AnchorForest, device: torch.device | str, dtype: torch.dtype
) -> torch.Tensor:
    """Cached ``[n_anchors, 2^depth]`` descendant-block table with stream-order tracking."""
    dev = torch.device(device)
    blocks, ready = _forest_blocks_entry(forest, _canonical_device_str(dev), dtype)
    _record_cached_cuda_ready(ready, dev, (blocks,))
    return blocks


def _replay_tables_ready(
    forest: AnchorForest, code: ConvCode, device: torch.device | str
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """Cached replay tables with CUDA cross-stream readiness and lifetime tracking."""
    dev = torch.device(device)
    tables = _replay_tables(forest, code, _canonical_device_str(dev))
    if dev.type == "cuda":
        with _replay_resident_lock:
            entry = _replay_table_ready.get(id(tables[2]))
            ready = entry[1] if entry is not None and entry[0]() is tables[2] else None
        _record_cached_cuda_ready(ready, dev, tables)
    return tables


def replay_body(
    body_bits: torch.Tensor,
    forest: AnchorForest,
    code: ConvCode,
    span: int = 1,
    initial_state: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """Replay the convolutional code from the body bits alone.

    This is the decoder's half of the round trip: it must land on the encoder's
    anchors using nothing but the stored bits, so the test that it equals
    ``EncodedUnit.anchors`` is the real proof the body is decodable.

    ``initial_state`` is the per-column register the stream starts from -- the
    INITIAL_STATE plane of a shard (``slicing.slice_unit``).  ``None`` is the
    pinned zero start every whole unit has and every kernel assumes.
    """
    require_memory(code)
    device = body_bits.device
    rows, cols = body_bits.shape
    require_body_super_symbols(rows, span)
    subsets, table_next, table_sub = _replay_tables_ready(forest, code, device)
    points = subsets.shape[1]
    shift = points.bit_length() - 1
    mask = (1 << shift) - 1

    # The recursion looks sequential -- state_r feeds state_{r+1} -- but
    # ConvCode.step is ``register >> 1`` over ``(bit << memory) | state``, a
    # pure shift register.  So state_r is nothing but the previous ``memory``
    # select bits, a *windowed function of the stored stream*, and the whole
    # replay has O(1) depth.  Walking it row by row instead cost ~6 kernel
    # launches per trellis step: 561 ms on a single 17k-row Linear, 38 minutes
    # of load-time decode on a 355B body.  Principle 1 -- that was the
    # measurement being wrong about the problem, not a price serving pays.
    #
    # The property is checked against ``code.step``, never assumed: a code that
    # failed it would decode to garbage in silence.  Checking on CPU once per
    # ``ConvCode`` avoids a per-call GPU-to-host sync and H2D constant upload.
    if type(code) is ConvCode:
        shifted = _is_shift_register_code(code)
    else:
        shifted = bool(
            torch.equal(
                table_next,
                (torch.arange(code.states, device=device) >> 1).expand(2, -1)
                | (torch.tensor([[0], [1 << (code.memory - 1)]], device=device)),
            )
        )
    if shifted and span > 1:
        return _replay_span(
            body_bits, subsets, table_sub, code.memory, span, initial_state
        )
    if shifted and code.memory <= 8:
        # Narrowing the body is a bandwidth choice too, and it is available
        # only while a code fits in a byte.  At R=9 this truncated the select
        # bit off every code and the replay diverged from row 1 on.
        body_fits = forest.rate <= 8
        body = (
            body_bits
            if body_bits.dtype == torch.uint8 or not body_fits
            else body_bits.to(torch.uint8)
        )
        # uint8 is a bandwidth choice, and it is only available while every
        # anchor index fits in one.  Above that it is a correctness bug.
        narrow = forest.grid.size <= 256 and points <= 256 and body_fits
        index_dtype = torch.uint8 if narrow else torch.int32
        args = (
            body,
            subsets.reshape(-1).to(index_dtype),
            table_sub.reshape(-1).to(torch.uint8),
            shift,
            mask,
            code.memory,
            points,
            initial_state,
        )
        run = _fused_replay() if body.is_cuda and narrow else None
        if run is not None:
            fused = _run_fused(run, args, "replay")
            if fused is not None:
                return fused.long()
        return _replay_core(*args).long()

    # A code whose step is not a shift register, or whose register is wider
    # than the byte ``_replay_core`` shifts (tessera#2840), still has to decode,
    # so the sequential walk stays as the general path rather than an assumption.
    fields = body_bits.long().reshape(rows // span, span, cols)
    select = (fields[:, 0] >> shift) & 1
    stored = (fields[:, 1:] >> shift) & (SUBSET_COUNT - 1)
    point = fields & mask
    anchors = torch.zeros(rows // span, span, cols, dtype=torch.long, device=device)
    state = (
        torch.zeros(cols, dtype=torch.long, device=device)
        if initial_state is None
        else initial_state.to(device).long().reshape(cols)
    )
    for sup in range(rows // span):
        super_label = table_sub[select[sup], state]
        first = (super_label - stored[sup].sum(dim=0)) % SUBSET_COUNT
        labels = torch.cat([first.unsqueeze(0), stored[sup]], dim=0)
        anchors[sup] = subsets[labels, point[sup]]
        state = table_next[select[sup], state]
    return anchors.reshape(rows, cols)


def replay_window(
    body_bits: torch.Tensor,
    window_bits: int,
    rate: int,
    initial_state: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """The window body's states from its bits alone (schema minor 2).

    ``state_t = ((state_{t-1} << R) | bits_t) mod 2^L`` from ``state_{-1} = 0``
    is a pure shift register, so a state is the last ``L`` bits of the
    column's stream: ``sum_j bits_{t-j} << jR`` over the ``ceil(L / R)``
    positions that reach back ``L`` bits, masked.  Closed form, one shifted
    add per tap, no walk down the column -- the same O(1)-depth property
    ``replay_body`` verifies for the convolutional code, here by construction.

    ``initial_state`` is ``state_{-1}``: what a **shard** inherits from the
    rows its parent holds above it (``slicing.slice_unit``).  Unrolling the
    same recursion gives

        state_t = (init << (t+1)R | sum_{j<=t} bits_j << (t-j)R) mod 2^L

    so the correction is a *left* shift growing with t -- the opposite
    direction to the convolutional register's, because this shift register
    runs the other way -- and it falls out of the mask on its own once
    ``(t+1)R >= L``.  ``None`` is the pinned zero start every whole unit has.
    """
    if not 1 <= rate <= window_bits:
        raise GrammarError(f"rate {rate} does not fit a {window_bits}-bit window")
    bits = body_bits.long()
    state = bits.clone()
    taps = -(-window_bits // rate)
    for tap in range(1, taps):
        state[tap:] |= bits[:-tap] << (tap * rate)
    if initial_state is not None:
        start = initial_state.to(state.device).long().reshape(1, -1)
        for tap in range(min(taps, state.shape[0])):
            state[tap] |= (start << ((tap + 1) * rate)).reshape(-1)
    return state & ((1 << window_bits) - 1)


def release_order(
    decoded: torch.Tensor, cols: int, superblock: int, counts: "tuple[int, ...]"
) -> torch.Tensor:
    """S9's release placement at an **explicit** per-superblock count vector.

    ``encode._canonical_release_order`` is this function at
    ``grammar.release_quota`` of a single total, and a test binds the two so
    they cannot drift.  A *shard* needs the general form, because its counts
    are not a quota over anything: they are the restriction of its parent's.

    Why the restriction is well defined -- the threshold argument.  Within one
    superblock the parent released the ``n`` positions of largest decoded
    ``|value|``, ties broken by ascending flat position.  That is a *threshold*
    set: there is a cutoff ``(tau, pos)`` in the total order such that a
    position is released exactly when it sits above the cutoff.  Intersecting a
    threshold set with any subset ``S`` of the superblock leaves the elements
    of ``S`` above the same cutoff -- which is the top ``|S and released|`` of
    ``S`` in the same order.  So a shard's released set *is* a legal S9
    placement for the shard, at the counts the restriction gives, and the
    decoded magnitudes it ranks by are the parent's own: a shard's body
    replays to the same codes and its scale field is the parent's restricted,
    so ``decoded`` agrees position for position.

    The order the counts must therefore travel on the wire: a shard writes its
    RELEASE plane with ``CountGranularity.PER_SUPERBLOCK`` counts, where a
    whole unit writes one total and lets the reader respread it.
    """
    device = decoded.device
    require_release_counts(counts, decoded.numel() // cols, cols, superblock)
    flat = decoded.abs().reshape(-1)
    position = torch.arange(flat.numel(), device=device)
    block_of = (position % cols) // superblock

    chosen = []
    for index, count in enumerate(counts):
        if not count:
            continue
        members = position[block_of == index]
        order = torch.argsort(flat[members], descending=True, stable=True)
        chosen.append(members[order[:count]])
    if not chosen:
        return torch.zeros(0, dtype=torch.long, device=device)
    return torch.cat(chosen)


def _grid_and_forests(forest):
    """``(grid, forests)`` from a forest, a rate->forest map, or a bare grid.

    A window body has no forests -- its table is on the unit -- so a reader
    holding only bytes resolves the grid and passes that.  A TCQ unit still
    needs its forests, and the grid is theirs.
    """
    if isinstance(forest, PayloadGrid):
        return forest, {}
    forests = forest if isinstance(forest, dict) else {forest.rate: forest}
    return next(iter(forests.values())).grid, forests


def _decode_window(unit: "EncodedUnit", grid: PayloadGrid, code_dtype) -> torch.Tensor:
    if unit.window_codes is None:
        raise GrammarError("a window body needs the unit's table")
    table = unit.window_codes.to(unit.body_bits.device).long()
    if table.numel() != 1 << unit.window_bits:
        raise GrammarError(
            f"the window table holds {table.numel()} entries, window_bits "
            f"{unit.window_bits} needs {1 << unit.window_bits}"
        )
    if table.numel() and int(table.max()) >= grid.size:
        raise GrammarError(
            f"the window table names code {int(table.max())} outside the "
            f"{grid.size}-code {grid.name} grid"
        )
    return _replay_window_codes(unit, table, code_dtype)


def _replay_window_codes(unit, table, code_dtype):
    bits, start = unit.body_bits, getattr(unit, "initial_state", None)
    if bits.is_cuda:
        return _window_codes_torch(unit, table.to(code_dtype), start)
    rows, cols = bits.shape
    width = index(unit.window_bits)
    if not 1 <= width <= native_wire._MAX_WINDOW_BITS:
        raise GrammarError(f"window bits must be in 1..{native_wire._MAX_WINDOW_BITS}, got {width}")
    rates = tuple(map(index, unit.rates))
    if len(rates) != cols:
        raise GrammarError(f"{len(rates)} rates for {cols} columns")
    for rate in rates:
        if not 1 <= rate <= width:
            raise GrammarError(f"rate {rate} does not fit a {width}-bit window")
    if not rows * cols:
        return torch.empty((rows, cols), dtype=code_dtype, device=bits.device)
    table = table.to(device=bits.device, dtype=code_dtype)
    if max(rates) > 8:
        # ABI 3 reads one byte per symbol, even for an int32 code table.
        if table.shape != (1 << width,) or (start is not None and start.shape != (cols,)):
            raise GrammarError("invalid window table or start state shape")
        return _window_codes_torch(unit, table, start)
    if bits.dtype != torch.uint8:
        if bits.is_floating_point() or bits.is_complex() or bits.dtype == torch.bool:
            raise GrammarError(f"window BODY bits must be an integer tensor, got {bits.dtype}")
        # Torch lacks CPU min/max kernels for unsigned integers wider than a byte.
        values = bits.detach().resolve_neg().numpy()
        low, high = int(values.min()), int(values.max())
        if low < 0 or high > 255:
            raise GrammarError(f"window BODY bits out of uint8 range: [{low}, {high}]")
        bits = bits.to(torch.uint8)
    if start is not None:
        start = start.to(device=bits.device, dtype=torch.int64)
    codes = native_wire.window_codes(bits, rates, width, start, table)
    if codes is None:
        raise GrammarError("tessera-wire-rs declined window table or start state")
    return codes


def _window_codes_torch(unit, table, start):
    assert unit.body_bits.is_cuda or max(unit.rates) > 8
    device = unit.body_bits.device
    rows, cols = unit.body_bits.shape
    code_dtype = table.dtype
    groups = _rate_columns(tuple(unit.rates), device)
    if len(groups) == 1 and groups[0][1] == slice(None):
        present = groups[0][0]
        states = replay_window(
            unit.body_bits,
            unit.window_bits,
            present,
            None if start is None else start.to(device),
        )
        return table[states]
    codes = torch.zeros(rows, cols, dtype=code_dtype, device=device)
    start_dev = None if start is None else start.to(device)
    for present, which in groups:
        states = replay_window(
            unit.body_bits[:, which],
            unit.window_bits,
            present,
            None if start_dev is None else start_dev[which],
        )
        codes[:, which] = table[states]
    return codes


def unpack_mxfp4(parsed) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover the two source byte tensors from a verified identity-v1 unit."""
    if parsed.manifest.body_recipe != "identity-v1":
        raise GrammarError("MXFP4 recovery requires identity-v1")
    unit = parsed.unit
    pairs = unit.body_bits
    even, odd = pairs[:, ::2], pairs[:, 1::2]
    packed = torch.stack(((even >> 4) | (odd & 0xf0), (even & 15) | (odd << 4)), 1).flatten(0, 1)
    ratio = parsed.manifest.scale_plane.global_scale
    g = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    words = (unit.scale_lut[unit.scale_refine.long()] >> 3) + (127 + g - 7)
    return packed, words.view(packed.shape[0], -1)


def decode_codes(
    unit: EncodedUnit,
    forest: AnchorForest,
    code: ConvCode,
    completion: int | None = None,
) -> torch.Tensor:
    """Full decode from stored planes to E2M1 nibbles, in wire order.

    The uniform-rate spelling of :func:`decode_codes_mixed`, and a delegation
    rather than a copy: the written-depth rule -- ``completion_limit`` bounds
    every read, and a truncating read narrows the stored completion word
    along with the descendant table -- lives there, once.  This wrapper used
    to carry its own read at the forest's full capacity, so a unit written at
    an intermediate completion depth decoded to plausible wrong codes here
    while the mixed decoder read it correctly, and an explicitly shallower
    read died as an IndexError because the stored word was never narrowed.
    """
    if getattr(unit, "body", BodyKind.TCQ) is BodyKind.WINDOW:
        # This is the single-forest TCQ path; a window body has no forest and
        # replays through ``decode_codes_mixed``.  Refuse rather than replay a
        # window stream through the convolutional code, which would decode to
        # plausible wrong weights.
        raise GrammarError(
            "decode_codes is the TCQ path; a window body decodes through "
            "decode_codes_mixed / reconstruct_unit with its grid"
        )
    stray = set(unit.rates) - {forest.rate}
    if stray:
        raise GrammarError(
            f"decode_codes holds one rate-{forest.rate} forest and the unit's "
            f"rates field also names rate(s) {sorted(stray)}: a mixed-rate "
            "unit decodes through decode_codes_mixed with a forest per rate"
        )
    return decode_codes_mixed(unit, forest, code, completion)


def dequantize(codes: torch.Tensor, scale: torch.Tensor, grid=None) -> torch.Tensor:
    """Codes times their half-block scale: the weights the runtime will see.

    ``codes`` is ``[steps, cols]``, one entry per *code*.  At arity 1 that is
    one per weight; above it, each code fans out to ``arity`` consecutive rows,
    which is the only place the tuple layout becomes visible outside the
    trellis.
    """
    from .alphabet import E2M1_GRID
    from ._encode_tables import grid_vector_table

    grid = grid or E2M1_GRID
    # ``.int()``: codes are uint8, and a uint8 index tensor is a boolean mask.
    # One gather per tuple component, each into its own rows: the weights
    # come out row-major, with no strided ``[steps, cols, k]`` copy.
    table = grid_vector_table(grid, codes.device)
    index = codes.reshape(-1).int()
    steps, cols = codes.shape
    out = torch.empty((steps, grid.arity, cols), dtype=table.dtype, device=codes.device)
    for component, values in enumerate(table.T):
        out[:, component] = values.index_select(0, index).view(steps, cols)
    return out.view(steps * grid.arity, cols) * scale


def materialize_nvfp4(
    codes: torch.Tensor,
    scale_base: torch.Tensor,
    scale_refine: torch.Tensor,
    group: int = 32,
    half: int = 16,
    scale_lut: "torch.Tensor | None" = None,
    scale_global: float = 1.0,
) -> "tuple[torch.Tensor, torch.Tensor, float]":
    """Pack to the standard NVFP4 layout: 2 nibbles/byte + one E4M3 per 16.

    Returns ``(packed[rows, cols//2] uint8, scales[rows, cols//half] uint8,
    global_scale float)`` -- NVFP4's two scale levels, both of them.
    Every Tessera code is a legal E2M1 nibble by construction -- the alphabet
    *is* the grid -- so this pads information, never truncates it, and the
    result is an ordinary NVFP4 tensor that stock kernels consume.
    """
    from .wire import nvfp4_scale_bytes, nvfp4_scale_bytes_lut

    rows, cols = codes.shape
    if cols % 2:
        raise GrammarError(f"{cols} columns cannot pack 2 nibbles to a byte")
    # One E4M3 per ``half`` columns: without a whole number of groups the
    # scale plane has ``rows * ceil(cols/half)`` elements while the NVFP4
    # layout wants ``rows * (cols // half)``, and the reshape below dies as a
    # bare RuntimeError.  Refuse by name instead, through the one place the
    # rule is written (``grammar.require_column_groups``) rather than a copy
    # of its words -- the kernel lane refuses the same widths from the same
    # function.
    require_column_groups(cols, half)
    low = codes[:, 0::2].to(torch.uint8)
    high = codes[:, 1::2].to(torch.uint8)
    packed = (low & 0xF) | ((high & 0xF) << 4)
    if scale_lut is not None:
        e4m3, global_scale = nvfp4_scale_bytes_lut(scale_refine, scale_lut, scale_global)
    else:
        e4m3, global_scale = nvfp4_scale_bytes(scale_base, scale_refine, group, half)
    return packed, e4m3.reshape(rows, cols // half), global_scale


def unit_half_scales(unit: "EncodedUnit") -> torch.Tensor:
    """The per-half scale a decoder derives from the unit's stored planes.

    Dispatches on the plane kind: S6b reads ``scale_base``/``scale_refine``
    through ``scales_from_planes``; a LUT plane reads the nibble through the
    unit's table and global.  Either way it is the only scale a reader has.
    """
    from .wire import scales_from_lut, scales_from_planes

    kind = getattr(unit, "scale_plane", ScalePlaneKind.S6B)
    if kind is ScalePlaneKind.CHANNEL:
        raise GrammarError(
            "a CHANNEL scale plane has no per-half scales: one word per output "
            "row; use unit_scale_field"
        )
    if kind is ScalePlaneKind.MX:
        raise GrammarError(
            "an MX scale plane has no per-half scales: one E8M0 word per "
            "32-weight block; use unit_scale_field or wire.mx_scales_from_plane"
        )
    if kind is ScalePlaneKind.LUT:
        if unit.scale_lut is None:
            raise GrammarError("a LUT scale plane needs the unit's table")
        return scales_from_lut(unit.scale_refine, unit.scale_lut, unit.scale_global)
    return scales_from_planes(unit.scale_base, unit.scale_refine, unit.group, unit.half)


def unit_scale_field(unit: "EncodedUnit", rows: int, cols: int) -> torch.Tensor:
    """The per-position scale ``[rows, cols]`` a decoder derives from the planes.

    One dispatch for every plane kind: a block plane's halves repeated along
    the row (``unit_half_scales``), a CHANNEL plane's row word times the
    global broadcast along it.  ``rows`` is weight rows -- a caller holding a
    k-tuple unit passes ``steps * arity``.
    """
    if getattr(unit, "scale_plane", ScalePlaneKind.S6B) is ScalePlaneKind.CHANNEL:
        from .scale_channel import channel_scale_field

        if unit.scale_rows is None:
            raise GrammarError("a CHANNEL scale plane needs the unit's row words")
        return channel_scale_field(unit.scale_rows, unit.scale_global, rows, cols)
    if getattr(unit, "scale_plane", ScalePlaneKind.S6B) is ScalePlaneKind.MX:
        from .wire import mx_scales_from_plane

        # One E8M0 per block of ``group`` consecutive columns of one row, laid
        # along the row: block ``b`` covers flat positions ``[32 b, 32 b + 32)``.
        blocks = mx_scales_from_plane(unit.scale_base)
        return _expand_mx_blocks(unit, blocks, rows, cols)
    return torch.repeat_interleave(unit_half_scales(unit), unit.half).reshape(rows, cols)


def _expand_mx_blocks(unit, blocks, rows, cols):
    if blocks.numel() * unit.group != rows * cols:
        raise GrammarError(
            f"an MX plane holds one word per {unit.group} weights: "
            f"{blocks.numel()} words for a {rows}x{cols} unit"
        )
    return torch.repeat_interleave(blocks, unit.group).reshape(rows, cols)


def require_untransformed(unit: "EncodedUnit", consumer: str) -> None:
    """Refuse a unit whose declared weight transforms ``consumer`` would drop.

    Segment-2a diagonals and the branch rotation are the two post-dequantize
    transforms the encoder priced into the wire: :func:`reconstruct_unit`
    undoes them AFTER the codes-times-scale product, so a tile that stops at
    that product is a *different Linear* -- wrong by a rank-1 factor or an
    orthogonal basis change, both of which look plausible and neither of which
    raises anything downstream.  A materialisation that does not apply the
    inverse transforms therefore refuses the unit by name here, where the
    served bytes are decided, rather than serving the transformed basis in
    silence (#233).  This is the one home for the torch materialisers every
    serving route's reference decode runs through
    (``materialize_fp8`` / ``materialize_bf16`` / ``stock.materialize_stock``);
    the kernel lanes' packers state their own refusals for the same fields
    (``lane_planes._pack_window_unit``, ``kernel_window._pack_window_unit``,
    ``kernel_window_gemv.prepare_from_parsed``).
    """
    if getattr(unit, "diagonals", None) is not None:
        raise GrammarError(
            f"{consumer} does not undo segment-2a diagonals: this unit carries "
            "fitted diagonals (unit.diagonals, the DIAG_SU/DIAG_SV planes), "
            "which reconstruct_unit applies as a rank-1 factor after "
            "dequantize; a tile materialised without them is a different "
            "Linear, not a lossier one. Decode through "
            "tessera.decode.reconstruct_unit, or encode without diagonals."
        )
    rotation = RotationState(getattr(unit, "rotation", RotationState.NONE))
    if rotation is not RotationState.NONE:
        raise GrammarError(
            f"{consumer} does not undo the unit's rotation: this unit is "
            f"rotated (unit.rotation = {rotation.name}, "
            "manifest.branch.rotation), which reconstruct_unit undoes as a "
            "basis change after dequantize; a tile served in the rotated "
            "basis computes a different Linear. Decode through "
            "tessera.decode.reconstruct_unit, or encode unrotated."
        )


def materialize_fp8(
    unit: "EncodedUnit",
    forest: "AnchorForest | dict[int, AnchorForest] | PayloadGrid",
    code: "ConvCode | None",
) -> "tuple[torch.Tensor, torch.Tensor]":
    """An E4M3 unit over a CHANNEL plane as the stock per-channel FP8 tensor.

    Returns ``(bytes uint8 [rows, cols], scale fp32 [rows])`` -- the
    ``weight`` / ``weight_scale`` pair a ``compressed-tensors`` FP8 checkpoint
    at ``strategy: channel`` carries, so a runtime that has never heard of
    Tessera serves the artifact W8A8 exactly as ``materialize_nvfp4`` lets
    one serve an E2M1 unit as NVFP4.  Codes map through the grid's ``native``
    bytes, so the two former-NaN slots land on their legal neighbour.
    """
    grid, forests = _grid_and_forests(forest)
    require_hardware_byte_grid(grid, purpose="materialize_fp8")
    if getattr(unit, "scale_plane", ScalePlaneKind.S6B) is not ScalePlaneKind.CHANNEL:
        raise GrammarError(
            "an FP8 per-channel tensor takes one scale per output row: the unit "
            f"carries a {unit.scale_plane.name} plane, which is a block layout"
        )
    require_untransformed(unit, "materialize_fp8")
    codes = decode_codes_mixed(unit, forest, code)
    native = torch.tensor(grid.native, dtype=torch.long, device=codes.device)
    rows, cols = codes.shape
    return (
        native[codes.long()].to(torch.uint8),
        (unit.scale_rows.to(codes.device).float() * float(unit.scale_global)).reshape(rows),
    )


def materialize_mxfp8(
    unit: "EncodedUnit",
    forest: "AnchorForest | dict[int, AnchorForest] | PayloadGrid",
    code: "ConvCode | None",
) -> "tuple[torch.Tensor, torch.Tensor]":
    """An E4M3 unit over the MX plane as the OCP MXFP8 block-scaled pair.

    Returns ``(tile uint8 [rows, cols], scales uint8 [rows, cols // 32])``:
    E4M3FN bytes through the grid's ``native`` map (so the two former-NaN
    slots land on their legal neighbour, exactly as ``materialize_fp8``) and
    the E8M0 plane reshaped so ``scales[r, b]`` scales ``tile[r, 32 b : 32 b +
    32]``.  That is the layout an MXFP8 block-scaled GEMM consumes, before
    any device-specific swizzle: the swizzle, the kernel and the served route
    are #443 bullets 3 and 6 and are not in this tree; nothing here dispatches.

    The pair is the reference decoder's own bytes, not a re-quantisation:
    :func:`mxfp8_dequantize` of it equals :func:`reconstruct_unit` bit for
    bit, and the tests pin that.
    """
    from .alphabet import require_mx_grid

    grid, forests = _grid_and_forests(forest)
    require_mx_grid(grid, purpose="materialize_mxfp8")
    if getattr(unit, "scale_plane", ScalePlaneKind.S6B) is not ScalePlaneKind.MX:
        raise GrammarError(
            "an MXFP8 pair takes one E8M0 scale per 32-weight block: the unit "
            f"carries a {unit.scale_plane.name} plane"
        )
    require_untransformed(unit, "materialize_mxfp8")
    codes = decode_codes_mixed(unit, forest, code)
    rows, cols = codes.shape
    blocks = unit.scale_base
    if blocks.numel() * unit.group != rows * cols or cols % unit.group:
        raise GrammarError(
            f"an MX plane holds one word per {unit.group} weights of one row: "
            f"{blocks.numel()} words for a {rows}x{cols} unit"
        )
    native = torch.tensor(grid.native, dtype=torch.long, device=codes.device)
    return (
        native[codes.long()].to(torch.uint8),
        blocks.to(device=codes.device, dtype=torch.uint8).reshape(rows, cols // unit.group),
    )


def mxfp8_dequantize(tile: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The reference reconstruction of an MXFP8 pair: ``e4m3(tile) * 2^(E-127)``.

    fp32 throughout, the E4M3 byte decoded exactly by the dtype and the E8M0
    byte by :func:`wire.mx_scales_from_plane`, so the product is the same
    fp32 :func:`reconstruct_unit` computes from the grid's value table and
    the unit's scale field.  This is the number a native kernel is held to.
    """
    from .wire import mx_scales_from_plane

    rows, cols = tile.shape
    blocks = scales.shape[1]
    if blocks == 0 or cols % blocks:
        raise GrammarError(f"a {rows}x{cols} tile does not divide into {blocks} scale blocks per row")
    group = cols // blocks
    if scales.shape[0] != rows:
        raise GrammarError(f"scales hold {scales.shape[0]} rows for a {rows}-row tile")
    values = tile.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    field = torch.repeat_interleave(
        mx_scales_from_plane(scales.reshape(-1)), group
    ).reshape(rows, cols)
    return values * field




def materialize_bf16(
    unit: "EncodedUnit",
    forest: "AnchorForest | dict[int, AnchorForest] | PayloadGrid",
    code: "ConvCode | None",
) -> "tuple[torch.Tensor, torch.Tensor]":
    """A BF16 unit as ``(tile bf16 [rows, cols], row scale fp32 [rows])``.

    The canonical reader computes the FP32 product of these factors.
    The kernel accumulates its dot in FP32 over the raw BF16 values.
    It applies the row scale before the final BF16 conversion.
    No per-weight BF16 conversion enters that dot.

    The plain BF16 checkpoint cannot carry separate scales. Its derived
    rendering lives in ``stock.materialize_stock``, not in this decoder.
    """
    grid, _forests = _grid_and_forests(forest)
    if grid.arity != 1 or grid.name != "BF16":
        raise GrammarError(
            f"materialize_bf16 needs the scalar BF16 grid, got {grid.name} "
            f"(arity {grid.arity}). Another grid's codes are not bf16 words: "
            "materialise E4M3 with materialize_fp8 and E2M1 with "
            "materialize_nvfp4."
        )
    if getattr(unit, "scale_plane", ScalePlaneKind.S6B) is not ScalePlaneKind.CHANNEL:
        raise GrammarError(
            "the 16-bit route is a CHANNEL plane's: the scale must be one "
            f"factor per output row for the route to apply it on the GEMM "
            f"output, and this unit carries a "
            f"{ScalePlaneKind(unit.scale_plane).name} plane"
        )
    require_untransformed(unit, "materialize_bf16")
    codes = decode_codes_mixed(unit, forest, code)
    values = grid_value_table(grid, codes.device)[codes.int()]
    scale = unit.scale_rows.to(codes.device).float() * float(unit.scale_global)
    return values.to(torch.bfloat16), scale.reshape(-1)


def decode_codes_mixed(
    unit: "EncodedUnit",
    forest: "AnchorForest | dict[int, AnchorForest]",
    code: ConvCode,
    completion: int | None = None,
    apply_release: bool = True,
) -> torch.Tensor:
    """Body + completion -> E2M1 nibbles, over a mixed-rate schedule.

    ``apply_release=False`` returns the **pre-release** codes, which is not a
    debugging convenience: §9 orders released positions by descending decoded
    magnitude on the pre-release decode, so a reader has to reproduce that
    intermediate state to know *which* positions the RELEASE plane refers to.
    The plane stores codes, never indices -- that is where its rate advantage
    comes from, and it is only decodable because the order is derivable.
    """
    grid, forests = _grid_and_forests(forest)
    device = unit.body_bits.device
    rows, cols = unit.body_bits.shape
    # uint8, not int64: a code is a 4-bit nibble.  Carrying the decoder's whole
    # output at eight bytes a nibble made the completion lookup cost more than
    # the trellis replay it followed.
    # A code is a nibble only on a 16-code grid.  ``uint8`` silently wraps at
    # 256, which a 1024-code k-tuple grid reaches -- and a wrapped code decodes
    # to a plausible wrong weight, never to an error.
    narrow = grid.size <= 256
    code_dtype = torch.uint8 if narrow else torch.int32
    if getattr(unit, "body", BodyKind.TCQ) is BodyKind.WINDOW:
        codes = _decode_window(unit, grid, code_dtype)
        if apply_release and unit.release_index.numel():
            codes = codes.contiguous()
            codes.reshape(-1)[unit.release_index] = unit.release_code.to(code_dtype)
        return codes
    groups = _rate_columns(tuple(unit.rates), device)
    single_full = len(groups) == 1 and groups[0][1] == slice(None)
    codes = None if single_full else torch.zeros(rows, cols, dtype=code_dtype, device=device)
    span = getattr(unit, "span", 1)
    # A shard's start state is per column, so it is sliced by the same
    # ``which`` the body is: a rate group's columns carry their own states.
    start = getattr(unit, "initial_state", None)
    if start is not None:
        start = start.to(device)
    # The depth the unit was WRITTEN at bounds the depth it can be read at.
    # ``completion_bits`` at level c is an index into ``reachable(anchor, c)``,
    # and the descendant order is a tree read most-significant-bit first, so the
    # same integer addresses a *different* node at a different level: reading a
    # level-1 index as a level-2 index lands in the wrong subtree.  This used to
    # default to the full capacity regardless of what the encoder spent, and it
    # was invisible -- ``encode_linear``'s round-trip check compares two decodes
    # that both made the assumption, so both were wrong identically.  Below the
    # rate cap it made every completion level decode as garbage, which is why
    # spending completion bits appeared to make the error *worse*.
    #
    # ``completion_limit`` is recovered from the artifact itself (the COMPLETION
    # plane's recorded element count), so a reader holding only bytes has it.
    # An explicit ``completion`` argument still truncates -- but it can only
    # truncate, never reach past what was written.
    for present, which in groups:
        picked = forests[present]
        depth = picked.cap - picked.rate
        limit = getattr(unit, "completion_limit", None)
        written = depth if limit is None else min(limit, depth)
        level = written if completion is None else min(completion, written)
        body = unit.body_bits.contiguous() if single_full else unit.body_bits[:, which].contiguous()
        comp = unit.completion_bits.contiguous() if single_full else unit.completion_bits[:, which].contiguous()
        # A truncating read must narrow the completion WORD as well as the
        # descendant table.  ``reachable`` keeps 2^level columns, but the
        # stored word still holds the full 2^written-wide index, so indexing
        # one with the other runs off the end -- on CUDA as a device-side
        # assert, on CPU as an IndexError.  The descendant order is a tree read
        # most-significant-bit first, so the ancestor at ``level`` is the top
        # ``level`` bits: shift the low (written - level) bits away.  This is a
        # no-op at level == written, which is why every existing test missed it
        # -- they all decode at the level they encoded.
        if level < written:
            comp = comp >> (written - level)
        subsets, table_next, table_sub = _replay_tables_ready(picked, code, device)
        blocks = _forest_blocks_tensor(picked, device, code_dtype)
        reachable = blocks[:, :: 1 << (depth - level)].contiguous()
        points = subsets.shape[1]
        shift = points.bit_length() - 1
        # The fused chain carries the whole trellis in uint8 for bandwidth.
        # Past a byte that is not a slow path, it is a wrong one -- so ask the
        # quantities.  ``picked.rate <= 8`` bounded the body word and nothing
        # else, and the anchor plane is tighter by a factor of two; ``points
        # <= 256`` bounded a Python int that only ever enters promoted
        # arithmetic.  Neither was reachable (``narrow`` caps a 256-code grid
        # at rate 7, so the anchor plane caps at 256), which is exactly why a
        # guard that says what it means is worth the line.  ``narrow`` stays:
        # it is what makes ``reachable`` a byte plane, and it keeps the fused
        # path over precisely the artifacts it already covered.
        run = (
            _fused_decode()
            if body.is_cuda
            and narrow
            and span == 1
            and _byte_chain_overflow(
                body_words=1 << picked.rate,
                anchors=subsets.numel(),
                states=1 << code.memory,
                completions=reachable.shape[1],
            )
            is None
            else None
        )
        start_slice = None if start is None else (start if single_full else start[which])
        args = (
            body if run is None or body.dtype == torch.uint8 else body.to(torch.uint8),
            subsets.reshape(-1).to(torch.uint8),
            table_sub.reshape(-1).to(torch.uint8),
            reachable.reshape(-1),
            comp if comp.dtype == torch.uint8 else comp.to(torch.uint8),
            shift,
            (1 << shift) - 1,
            code.memory,
            points,
            reachable.shape[1],
            start_slice,
        )
        if run is not None:
            fused = _run_fused(run, args, "decode")
            if fused is not None:
                if single_full:
                    codes = fused
                else:
                    codes[:, which] = fused
                continue
        anchors = replay_body(
            body, picked, code, span, start_slice
        )
        decoded = reachable.long()[anchors, comp.long()].to(code_dtype)
        if single_full:
            codes = decoded
        else:
            codes[:, which] = decoded
    if apply_release and unit.release_index.numel():
        codes = codes.contiguous()
        codes.reshape(-1)[unit.release_index] = unit.release_code.to(code_dtype)
    return codes


def reconstruct_unit(
    unit: "EncodedUnit",
    forest: "AnchorForest | dict[int, AnchorForest]",
    code: ConvCode,
    scale: torch.Tensor | None = None,
    completion: int | None = None,
) -> torch.Tensor:
    """The whole inverse path: body -> codes -> weights -> 2a -> rotation.

    Undone in the exact reverse of the order the encoder applied them (S5's
    segment order read backwards).  Getting this order wrong produces weights
    that are wrong by a rank-1 factor or an orthogonal transform -- both of
    which look plausible and neither of which the round-trip test tolerates.

    ``scale`` defaults to the scale **derived from the unit's own stored
    segment-2b bytes** via S6b, which is the only scale a decoder reading an
    artifact can have.  Accepting the encoder's float tensor instead -- which
    this function used to require -- leaves the S6b codec untested, and S6b's
    round-trip is exactly what the doc says T-nvfp4-class is conjectural
    without.  The argument survives only so a test can pass a *different* scale
    and watch the reconstruction move.
    """
    grid, _ = _grid_and_forests(forest)
    return _weights_from_codes(unit, grid, decode_codes_mixed(unit, forest, code, completion), scale)


def _reconstruct_framed_unit(unit, forest, code):
    """Reconstruct after the writer or metadata reader checked the actual plane words."""
    from .wire import _mx_scales_from_words, _scales_from_lut_indices

    grid, _ = _grid_and_forests(forest)
    if unit.body is BodyKind.WINDOW and not unit.release_index.numel():
        table = unit.window_codes.to(unit.body_bits.device)
        codes = _replay_window_codes(unit, table, torch.uint8 if grid.size <= 256 else torch.int32)
    else:
        codes = decode_codes_mixed(unit, forest, code)
    scale = None
    steps, cols = unit.body_bits.shape
    rows = steps * grid.arity
    if unit.scale_plane is ScalePlaneKind.MX:
        scale = _expand_mx_blocks(unit, _mx_scales_from_words(unit.scale_base), rows, cols)
    elif unit.scale_plane is ScalePlaneKind.LUT:
        # The reader checked indices for short tables. Every packed nibble
        # addresses a full table. Both checks precede verification.
        halves = _scales_from_lut_indices(unit.scale_refine.long(), unit.scale_lut, unit.scale_global)
        scale = torch.repeat_interleave(halves, unit.half).reshape(rows, cols)
    return _weights_from_codes(unit, grid, codes, scale)


def _weights_from_codes(unit, grid, codes, scale):
    from .diagonals import undo_diagonals, undo_rotation

    # ``body_bits`` is one row per CODE; the scale planes are per position.
    steps, cols = unit.body_bits.shape
    rows = steps * grid.arity
    if scale is None:
        scale = unit_scale_field(unit, rows, cols)
    out = dequantize(codes, scale, grid)
    if unit.diagonals is not None:
        out = undo_diagonals(out, unit.diagonals)
    return undo_rotation(out, unit.rotation, unit.rotation_block)
