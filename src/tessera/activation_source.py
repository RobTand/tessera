"""Activation-aware encoder settings and capture seals."""
from __future__ import annotations

import collections.abc
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import weakref
from types import MappingProxyType
from typing import Mapping, NamedTuple

import torch

from .diagonals import checked_ldl_for_encode, rotation_block_for, transport_metric
from .errors import GrammarError
from .row_weight import check_row_weight
from .hessian_capture import (CAPTURE_CONTEXT, HESSIAN_IDENTITY, REFERENCE_OWNER_TYPES,
                              READ_BYTES, _HeldFile, _pairs, _sha)
from . import tensor_digest
from .manifest import RotationState, ScalePlaneKind
from .wire_recipes import _PLANE_NAMES, _plane_name


#: What to do with an input Hessian when a caller supplies one.  These are
#: not encoder defaults -- ``encode_unit`` cannot invent a Hessian, so its own
#: ``ldl``/``refit_metric`` stay ``None`` and a weights-only encode is byte for
#: byte what it always was.  They are the ANSWER to "an exporter has H; now
#: what", and every one of them is measured
#: (``docs/measurements/tessera-ldlq-window-served-2026-09-02.md``): on
#: Qwen3-0.6B's FP8 wire at 4.07 bpp, served KL-vs-BF16 on vanilla vLLM goes
#: 0.1512 -> 0.1129 with LDLQ and -> 0.1046 with the full-Hessian row-scale
#: refit as well (top-1 agreement 78.1% -> 81.5%), at identical bytes; on six
#: GLM experts the out-space geomean is 0.932x at the same settings.
#: ``sigma`` and ``block`` are the pair the held-out weight-space sweep chose
#: over {0.3, 1, 3, 10} x {32, 128}; ``"hessian"`` is the exact quadratic, not
#: a diagonal power, because the row's true proxy loss has a closed form.
#: The block half of that sweep has since been *derived*:
#: ``compensate.block_penalty(H_reg, block)`` prices what a block costs
#: against full feedback in closed form, and ``compensate.choose_ldl_block``
#: picks the largest block inside a budget.  It says this 32 is a good default
#: for GLM experts (b16 buys 0.17%) and a poor one for dense Qwen attention
#: (b8 buys 7.3%), so a caller that holds an H should price its own block
#: rather than inherit this constant.  The ``floor`` to pass on *this* path is
#: **1**: the block here goes to ``encode_unit(ldl=...)``, which reads the
#: scale plane once per pass before the block loop and refits it after, so no
#: scale group constrains the schedule (tessera#95).  The constant stays 32
#: because moving it is a quality-for-encode-time trade nobody has priced
#: (tessera#60).
#:
#: A caller that wants the derived block instead of the constant passes a
#: **budget** rather than an int -- ``ldlq_block={"max_penalty": 1.02}`` -- and
#: every unit then gets the largest block whose predicted penalty is inside it,
#: priced from that unit's own Hessian.  That is the only spelling under which
#: one export gives GLM's experts a coarse block and dense attention a fine
#: one, which is what the two measured populations ask for; a global flip to
#: another constant cannot (tessera#12, tessera#60).
DEFAULT_LDLQ_SIGMA = 1.0
DEFAULT_LDLQ_BLOCK = 32

#: The refit objective is per **scale plane**, and that is a measurement, not a
#: taste.  What decides it is not which objective is more faithful but which one
#: the plane's refit can *solve*:
#:
#: * ``channel`` -- one scalar per output row, rows independent under H, so the
#:   exact ``hessian`` quadratic has a closed-form minimiser and there is no
#:   table to fit.  It wins: 0.5982x vs h^1.0's 0.6376x out-space on the FP8
#:   wire, and served KL 0.1512 -> 0.1046
#:   (``tessera-ldlq-window-served-2026-09-02.md``).
#: * ``lut16`` -- one scale per sixteen input columns, all coupled by H, and
#:   sixteen shared table entries.  Under a **diagonal** metric the blocks
#:   decouple and both the coordinate step and the table fit are exact; under
#:   the full H neither is (Jacobi + one row step length, separable table fit),
#:   and the full-H arm converges to a worse point of *its own* quadratic --
#:   0.05541 vs h^1.0's 0.05393 on the fit rows, 0.05584 vs 0.05417 held out
#:   (``tessera-ldlq-lut-plane-served-2026-09-02.md``).
#: * ``s6b`` -- grouped ``(base, refine)`` words with no metric-aware refit at
#:   all, so LDLQ runs alone.  This one is a statement about the code, not a
#:   measurement.
#:
#: A plain string still means "this objective on every plane".  ``sigma`` and
#: ``block`` are the pair the held-out weight-space sweep chose over
#: {0.3, 1, 3, 10} x {32, 128}.
DEFAULT_REFIT_OBJECTIVE = MappingProxyType({
    "channel": "hessian",
    "lut16": "h^1.0",
    "s6b": "plain",
})


# Keep up to two batches of eight small metrics. Eight 5120-column FP32
# matrices with LDL factors and diagonals fit in 2 GiB. Reserve at most
# one eighth of CUDA memory for this cache. Caller copies have separate owners.
DEFAULT_METRIC_CACHE_ENTRIES = 16
DEFAULT_METRIC_CACHE_BYTES = 2 * 1024**3


class _UnitMetric(NamedTuple):
    regularized: torch.Tensor | None
    ldl: torch.Tensor | None
    diagonal: torch.Tensor | None
    block: int | None
    held: bool
    zero_hessian: bool | None
    captured: torch.Tensor | None

    def tensors(self):
        return (t for t in (self.regularized, self.ldl, self.diagonal) if t is not None)


class _MetricCache:
    """Share private disk metrics by content. Serialize only identical misses."""

    def __init__(self):
        self.lock = threading.Lock()
        # The last reader releases the lock for this key. Keep no history of misses.
        self.loads = weakref.WeakValueDictionary()
        self.entries = collections.OrderedDict()
        self.nbytes = 0

    def load_lock(self, slot):
        with self.lock:
            return self.loads.setdefault(slot, threading.Lock())

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.nbytes = 0

    def get(self, slot):
        with self.lock:
            entry = self.entries.get(slot)
            if entry is None:
                return None
            self.entries.move_to_end(slot)
        _, metric, ready = entry
        if ready is not None:
            stream = torch.cuda.current_stream(metric.regularized.device)
            stream.wait_event(ready)
            for tensor in metric.tensors():
                tensor.record_stream(stream)
        return metric

    def put(self, slot, metric):
        H_reg = metric.regularized
        size = sum(t.nbytes for t in metric.tensors())
        limit = DEFAULT_METRIC_CACHE_BYTES
        if H_reg.is_cuda:
            limit = min(limit, torch.cuda.get_device_properties(H_reg.device).total_memory // 8)
        if DEFAULT_METRIC_CACHE_ENTRIES <= 0 or limit <= 0 or size > limit:
            return
        ready = torch.cuda.current_stream(H_reg.device).record_event() if H_reg.is_cuda else None
        with self.lock:
            while len(self.entries) >= DEFAULT_METRIC_CACHE_ENTRIES or self.nbytes + size > limit:
                _, (removed, _, _) = self.entries.popitem(last=False)
                self.nbytes -= removed
            self.entries[slot] = size, metric, ready
            self.nbytes += size


class _CaptureSeal(NamedTuple):
    """What ``ActivationSource`` sealed, kept so a later read can be proved
    against it: the published digest, the identity fields it covered, and one
    content digest per unit.  ``ActivationSource`` owns neither its mapping
    nor its tensors (both are the caller's, and the frozen dataclass freezes
    only the field binding), so the seal is the snapshot and every read is
    checked against it rather than trusted (tessera#302)."""

    sha256: str
    identity: "Mapping[str, object]"
    units: "Mapping[str, str]"
    unit_names: frozenset[str]


_SEAL_PREFETCH_ENV = "TESSERA_SEAL_PREFETCH"
# What ``_seal`` keeps. A sibling at another sigma takes its root's (``with_ldlq_sigma``).
_SEAL_STATE = ("_capture_seal", "_seal_memo", "_seal_memo_lock", "_seal_prefetch_stop",
               "_seal_prefetch_thread")


def _ldlq_sigma_setting(sigma):
    """The drivers' spelling of the LDLQ regulariser: a finite negative value turns LDLQ off.

    ``ActivationSource`` refuses every other value that is not finite and positive.
    """
    return None if sigma is not None and not isinstance(sigma, bool) and -math.inf < sigma < 0 else sigma


class _UnitDigest(NamedTuple):
    """One unit's content digest, taken ahead of its consumption.

    ``signature`` is the tensor as it was digested -- device, dtype, shape,
    strides, storage pointer and byte bound, version counter -- and
    ``fingerprint`` is ``tensor_digest.host_fingerprint`` of the bytes that
    went into ``sha256``.  ``_require_sealed_unit`` accepts the digest only
    for a tensor with the same signature whose bytes, re-read on the device
    at consumption, fingerprint to the same integer; anything else is
    digested inline as before.

    The fingerprint is an exact sum of the tensor's int32 words, not a
    hash: it catches every edit that changes the sum -- a value written in
    place, a plane replaced, a row zeroed -- and is blind to an edit that
    preserves it (two words swapped, a delta moved between words).  The
    signature's version counter catches in-place edits made through torch;
    what neither sees is an out-of-band write that keeps the word sum and
    the version, and that is the trade the memo makes for one reduction
    instead of a 64 MiB host copy and a sha256 per unit per call.
    ``TESSERA_SEAL_PREFETCH=0`` restores the inline digest.
    """

    signature: tuple
    fingerprint: int
    sha256: str


def _resolve_seal_prefetch() -> bool:
    """``TESSERA_SEAL_PREFETCH``: ``1`` (unset) digests ahead, ``0`` inline."""
    raw = os.environ.get(_SEAL_PREFETCH_ENV)
    if raw is None or raw == "1":
        return True
    if raw == "0":
        return False
    raise GrammarError(f"{_SEAL_PREFETCH_ENV}={raw!r} is not 0 or 1")


def _tensor_signature(H: "torch.Tensor") -> tuple:
    try:
        version = H._version
    except RuntimeError:            # an inference tensor tracks no version
        version = None
    storage = H.untyped_storage()
    return (H.device.type, H.device.index, str(H.dtype), tuple(H.shape),
            tuple(H.stride()), H.storage_offset(), storage.data_ptr(),
            storage.nbytes(), version)


def device_fingerprint(H: "torch.Tensor") -> int:
    """``tensor_digest.host_fingerprint`` of ``H``'s bytes, read where ``H`` lives.

    The consumer's half of the seal memo: the same exact integer sum over
    the same bytes, computed on the tensor about to be encoded, so a unit
    edited after it was digested -- in place, through ``.data``, from another
    stream -- does not fingerprint to what the digest covered.  One read of
    the tensor and one host round trip, against a full stage-and-hash.
    """
    flat = H.detach().contiguous().reshape(-1)
    raw = flat.view(torch.uint8)
    if raw.numel() % 4 == 0:
        return int(raw.view(torch.int32).sum(dtype=torch.int64))
    return int(raw.sum(dtype=torch.int64))


def _prefetch_seal_digests(read_units, roster, memo: dict, lock, stop) -> None:
    """Digest ``roster`` in order on a helper thread, into ``memo``.

    ``read_units()`` returns the mapping to read, or ``None`` when its owner
    has closed, and it is called per unit so the helper never holds the
    population itself.  A CUDA unit is staged through one pinned buffer per
    shape on this thread's own stream -- a stream-level sync, which the
    capture contract in ``window_viterbi`` permits beside an open capture on
    the encoder's thread -- and hashed with the GIL released; a CPU unit is
    hashed where it is.  The digest is ``tensor_digest.digest_host_tensor`` of
    the staged bytes: what ``tensor_identity`` would have returned, bit for
    bit, since ``copy_`` into a same-dtype contiguous buffer is what
    ``.cpu().contiguous()`` does.
    """
    from .tensor_digest import digest_host_tensor, host_fingerprint

    stream = None
    pinned: dict = {}
    for name in roster:
        if stop.is_set():
            return
        with lock:
            if name in memo:
                continue
        units = read_units()
        if units is None:
            return
        H = units.get(name)
        if not isinstance(H, torch.Tensor):
            continue
        signature = _tensor_signature(H)
        source = H.detach()
        if source.is_cuda:
            key = (source.dtype, tuple(source.shape))
            buffer = pinned.get(key)
            if buffer is None:
                buffer = pinned[key] = torch.empty(
                    source.shape, dtype=source.dtype, pin_memory=True)
                if len(pinned) > 4:
                    pinned.pop(next(iter(pinned)))
            if stream is None:
                stream = torch.cuda.Stream(device=source.device)
            with torch.cuda.stream(stream):
                buffer.copy_(source, non_blocking=True)
            stream.synchronize()
            value = buffer
        else:
            value = source.cpu().contiguous()
        entry = _UnitDigest(signature, host_fingerprint(value), digest_host_tensor(value))
        with lock:
            memo.setdefault(name, entry)


class _Copies(collections.abc.Mapping):
    """A read-only map of held tensors that hands out a fresh copy per read.

    ``MappingProxyType`` freezes keys, not the tensors behind them: a caller's
    in-place ``flip_`` on a value it read would rewrite what ``for_unit``
    hands the encoder while every identity kept the digest taken at
    construction, and a cached unit encoded under the old bytes would still
    be accepted.
    """

    def __init__(self, held: dict) -> None:
        self._held = held

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._held[key].clone()

    def __iter__(self):
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)


_HOUT_SCHEMA = "tessera.hout_diags_index.v1"
_HOUT_DTYPES = {"F32": torch.float32, "F64": torch.float64}


def _hout_digest(identities):
    digest = hashlib.sha256()
    for key in sorted(identities):
        digest.update(b"\0" + key.encode() + b"\0" + identities[key]["sha256"].encode())
    return digest.hexdigest()


def _check_hout(key, tensor):
    try:
        check_row_weight(tensor)
    except GrammarError as error:
        raise GrammarError(f"hout_diags[{key!r}]: {error}") from None


def _read_range(held, offset, size):
    data = os.pread(held.fd, size, offset)
    if len(data) != size:
        raise GrammarError(f"short hout_diags read at byte {offset}")
    return data


def _hout_layout(units, size, *, indexed=False):
    """Check the closed vector schema and exact coverage of the data region."""
    fields = {"dtype", "shape", "data_offsets"}
    if indexed:
        fields.add("sha256")
    if not isinstance(units, Mapping) or not units:
        raise GrammarError("hout_diags needs a nonempty unit map")
    ranges = []
    for name, item in units.items():
        if not isinstance(name, str) or not name or not isinstance(item, Mapping) or set(item) != fields:
            raise GrammarError(f"invalid hout_diags fields for {name!r}")
        dtype, shape, offsets = item["dtype"], item["shape"], item["data_offsets"]
        if (not isinstance(dtype, str) or dtype not in _HOUT_DTYPES
                or not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int or shape[0] <= 0
                or not isinstance(offsets, list) or len(offsets) != 2 or any(type(i) is not int for i in offsets)
                or offsets[1] - offsets[0] != shape[0] * _HOUT_DTYPES[dtype].itemsize
                or indexed and not _sha(item["sha256"])):
            raise GrammarError(f"invalid hout_diags dtype, shape, data_offsets or sha256 for {name!r}")
        ranges.append((*offsets, name))
    ranges.sort()
    cursor = 0
    for begin, end, name in ranges:
        if begin != cursor or end > size:
            raise GrammarError(f"invalid hout_diags data_offsets for {name!r}")
        cursor = end
    if cursor != size:
        raise GrammarError("hout_diags data_offsets disagree with file size")
    return ranges


@contextmanager
def _hout_file(path):
    """Keep the same regular file open through header, payload and final path checks."""
    try:
        with closing(_HeldFile(Path(path).absolute(), cap=sys.maxsize)) as held:
            prefix = _read_range(held, 0, 8)
            length = int.from_bytes(prefix, "little")
            # Safetensors limits the JSON header to 100 MB.
            if not 0 < length <= min(100_000_000, held.stat.st_size - 8):
                raise GrammarError("invalid hout_diags safetensors header length")
            raw = _read_range(held, 8, length)
            units = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
            if not raw.startswith(b"{") or not isinstance(units, dict):
                raise GrammarError("invalid hout_diags safetensors header")
            metadata = units.pop("__metadata__", {})
            if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
                raise GrammarError("invalid hout_diags safetensors metadata")
            ranges = _hout_layout(units, held.stat.st_size - 8 - length)
            yield held, prefix, raw, units, ranges
            held.check()
    except (OSError, ValueError, RecursionError) as error:
        raise GrammarError(f"cannot read hout_diags from {path}: {error}") from error


def build_hout_diags_index(path) -> dict:
    """Read one safetensors file once. Bind its full digest, header and each row vector.

    Save this index with the trusted capture. The per-unit digest uses the same
    dtype, shape and contiguous bytes as tensor_identity.
    """
    with _hout_file(path) as (held, prefix, raw, units, ranges):
        digest = hashlib.sha256(prefix)
        digest.update(raw)
        start = 8 + len(raw)
        for begin, end, name in ranges:
            entry = units[name]
            dtype = _HOUT_DTYPES[entry["dtype"]]
            unit = tensor_digest._contiguous_tensor_hasher(str(dtype), entry["shape"])
            for pos in range(begin, end, READ_BYTES):
                data = bytearray(_read_range(held, start + pos, min(READ_BYTES, end - pos)))
                digest.update(data)
                unit.update(data)
                _check_hout(name, torch.frombuffer(data, dtype=dtype))
            entry["sha256"] = unit.hexdigest()
        return dict(schema=_HOUT_SCHEMA, file_bytes=held.stat.st_size, file_sha256=digest.hexdigest(),
                    header_sha256=hashlib.sha256(raw).hexdigest(), hout_diag_sha256=_hout_digest(units),
                    units=units)


def _check_hout_index(index, size, raw, header, expected):
    fields = {"schema", "file_bytes", "file_sha256", "header_sha256", "hout_diag_sha256", "units"}
    if (not isinstance(index, Mapping) or set(index) != fields or index["schema"] != _HOUT_SCHEMA
            or type(index["file_bytes"]) is not int or index["file_bytes"] != size
            or not _sha(index["file_sha256"]) or index["header_sha256"] != hashlib.sha256(raw).hexdigest()
            or expected is not None and expected != index["file_sha256"]):
        raise GrammarError("hout_diags index schema, file size or sha256 mismatch")
    units = index["units"]
    _hout_layout(units, size - 8 - len(raw), indexed=True)
    if units.keys() != header.keys():
        raise GrammarError("hout_diags index unit names differ from the header")
    for name, entry in header.items():
        if units[name] != dict(entry, sha256=units[name]["sha256"]):
            raise GrammarError(f"hout_diags index metadata differs for {name!r}")
        entry["sha256"] = units[name]["sha256"]
    parent = _hout_digest(header)
    if parent != index["hout_diag_sha256"]:
        raise GrammarError("hout_diags index parent sha256 mismatch")
    return parent


@dataclass(frozen=True, init=False, eq=False, slots=True, repr=False)
class HoutDiagsSubset(collections.abc.Mapping):
    """Authenticated row weights. Each lookup gives the caller a private tensor."""

    _vectors: Mapping[str, tuple[torch.dtype, bytes]]
    _identities: Mapping[str, Mapping]
    hout_diag_sha256: str | None

    def __init__(self, path, units, *, expected_file_sha256=None, index=None):
        if index is None and expected_file_sha256 is None:
            raise GrammarError("hout_diags requires a trusted index or expected_file_sha256")
        if expected_file_sha256 is not None and not _sha(expected_file_sha256):
            raise GrammarError("invalid hout_diags expected_file_sha256")
        names = (units,) if isinstance(units, str) else tuple(units)
        if not names or not all(isinstance(name, str) and name for name in names):
            raise GrammarError("hout_diags requires nonempty unit names")
        vectors, identities = {}, {}
        with _hout_file(path) as (held, _, raw, header, _):
            for name in names:
                if name not in header:
                    raise GrammarError(f"no hout_diag for {name!r}")
            if index is None:
                held.read(expected=expected_file_sha256)
                parent = None
            else:
                parent = _check_hout_index(index, held.stat.st_size, raw, header, expected_file_sha256)
            for name in dict.fromkeys(names):
                entry = header[name]
                begin, end = entry["data_offsets"]
                data = _read_range(held, 8 + len(raw) + begin, end - begin)
                dtype = _HOUT_DTYPES[entry["dtype"]]
                value = torch.frombuffer(bytearray(data), dtype=dtype)
                _check_hout(name, value)
                identity = tensor_digest.tensor_identity(value)
                if index is not None and identity["sha256"] != entry["sha256"]:
                    raise GrammarError(f"hout_diags sha256 mismatch for {name!r}")
                vectors[name] = dtype, data
                identities[name] = MappingProxyType(dict(identity, shape=tuple(identity["shape"])))
        object.__setattr__(self, "_vectors", MappingProxyType(vectors))
        object.__setattr__(self, "_identities", MappingProxyType(identities))
        object.__setattr__(self, "hout_diag_sha256", parent)

    def __getitem__(self, key):
        dtype, data = self._vectors[key]
        return torch.frombuffer(bytearray(data), dtype=dtype)

    def __iter__(self):
        return iter(self._vectors)

    def __len__(self):
        return len(self._vectors)


def load_hout_diags_subset(path, units, *, expected_file_sha256: str | None = None,
                           index: Mapping | None = None) -> HoutDiagsSubset:
    """Load exact unit names. Supply a trusted index to read only selected ranges.

    With an index, the optional file pin checks the index's source identity.
    Unselected bytes are never read. Without an index, stream the file against
    the required pin. This mode can identify units but cannot sign a checkpoint.
    """
    return HoutDiagsSubset(path, units, expected_file_sha256=expected_file_sha256, index=index)


def _check_refit_objective(obj: str) -> None:
    """One refit objective spelling, checked where every path can reach it."""
    if not isinstance(obj, str):
        raise GrammarError(f"a refit objective is a string, got {obj!r}")
    if obj not in ("hessian", "plain") and not obj.startswith("h^"):
        raise GrammarError(
            f"unknown refit objective {obj!r}: 'hessian' (the exact quadratic), "
            "'plain' (unweighted) or 'h^ALPHA' (a diagonal power)"
        )
    if obj.startswith("h^"):
        try:
            alpha = float(obj.removeprefix("h^"))
        except ValueError:
            raise GrammarError(f"{obj!r} is not a diagonal power h^ALPHA") from None
        if not math.isfinite(alpha):
            raise GrammarError(f"{obj!r} needs a finite exponent in h^ALPHA")


def _check_metric(H: torch.Tensor, name: str, *, captured: bool = False,
                  symmetrize: bool = False) -> torch.Tensor:
    """Check both triangles. Remove accepted skew before a transform can amplify it."""
    diag = H.diagonal()
    valid_diag = (diag.isfinite() & (diag >= 0)).all()
    if not bool(valid_diag & H.isfinite().all()):
        if not bool(valid_diag):
            raise GrammarError(f"{name} diagonal must contain finite non-negative values")
        raise GrammarError(f"{name} must contain only finite values")
    if not torch.equal(H, H.T):
        # FP32 Gram accumulation and diagonal scaling round each triangle
        # separately. Bound their difference relative to sqrt(Hii Hjj).
        scale = diag.sqrt()
        tolerance = torch.outer(scale * 1e-4, scale)
        if not captured:
            # R^T H R can leave FP64 roundoff even when a diagonal cancels.
            tolerance.add_(max(128, H.shape[0]) * torch.finfo(torch.float64).eps * diag.max())
        if bool(((H - H.T).abs_() > tolerance).any()):
            raise GrammarError(f"{name} must be symmetric")
        if symmetrize:
            return H.mul(0.5).add_(H.T, alpha=0.5)
    return H


def _is_zero_ieee(value, word_dtype):
    words = value.contiguous().view(word_dtype)
    return not bool((words & torch.iinfo(word_dtype).max).any())


def _is_zero_hessian(captured):
    # Inspect the captured magnitude bits so casts and denormal modes cannot hide them.
    word_dtype = {
        torch.float32: torch.int32,
        torch.float64: torch.int64,
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
    }.get(captured.dtype)
    if word_dtype is None:
        captured, word_dtype = captured.float(), torch.int32
    return _is_zero_ieee(captured.diagonal(), word_dtype) and _is_zero_ieee(captured, word_dtype)


def _coerce_refit_objective(obj, field: str):
    """One refit-objective attribute, checked where every path can reach it.

    ``field`` names the ``ActivationSource`` attribute being set, so a refusal
    says which leg it is.  A plain string means every plane; a map is keyed by
    the config's own plane spelling, because what the refit can solve exactly
    is a property of the plane (see ``DEFAULT_REFIT_OBJECTIVE``).  The base
    leg and the trailing leg share this one home (tessera#103): two copies of
    the check would drift, and the merge guard compares the two legs it wrote
    from here.
    """
    if isinstance(obj, str):
        _check_refit_objective(obj)
        return obj
    try:
        items = dict(obj)
    except TypeError:
        raise GrammarError(
            f"{field} must be an objective or a plane -> objective "
            f"mapping, got {obj!r}") from None
    if not items:
        raise GrammarError(
            f"an empty {field} map names no plane, so every export "
            "through it would refuse; pass an objective string instead")
    _check_plane_keys(items, field)
    for plane, value in items.items():
        if plane != "mx" or value != "diagonal":
            _check_refit_objective(value)
    return MappingProxyType(items)


def _check_plane_keys(items: dict, field: str) -> None:
    """The keys of a per-plane map, checked once for every field that has one.

    Both per-plane settings -- the refit objective and the sweep flag -- are
    keyed by the *config's* plane spelling rather than by ``ScalePlaneKind``,
    because the map travels into ``tessera_config.json`` and the merge guard
    compares it there.  A typo'd key would otherwise be a plane nobody names,
    which resolves to whatever the field's missing-key rule is and raises
    nothing.
    """
    unknown = sorted(set(items) - set(_PLANE_NAMES.values()))
    if unknown:
        raise GrammarError(
            f"{unknown} are not scale planes: the {field} map is keyed by the "
            f"config's own plane spelling, one of "
            f"{sorted(_PLANE_NAMES.values())}")


def _coerce_refit_gauss_seidel(obj):
    """``refit_gauss_seidel``: a bool for every plane, or ``{plane: bool}``.

    Per-plane for the same reason its sibling is (tessera#107): the sweep is
    an option *of the LUT plane's* block-scale refit, and ``encode_linear``
    refuses it anywhere else rather than ignore it -- so one bool applied to
    every unit cannot be true on a checkpoint whose units sit on different
    planes.  GLM is exactly that shape -- E4M3/CHANNEL attention beside
    E2M1x2/LUT16 experts -- and ``tessera.export_serving``
    builds it from ONE ``ActivationSource``, reading ``(grid, q256)`` per
    member, so a bare ``True`` refuses at the first CHANNEL unit and the
    sweep cannot be measured on that model at all.  ``{"lut16": True}`` is
    one value the whole export can carry: the LUT units sweep, the CHANNEL
    units do not, and the config records which planes swept.

    A map with no plane set to ``True`` is refused rather than accepted as a
    second spelling of ``False``: it encodes the same bytes while comparing
    unequal to ``False`` at the merge guard, so two parts of one checkpoint
    that spell the default differently would refuse over bytes that agree.
    """
    if isinstance(obj, bool):
        return obj
    try:
        items = dict(obj)
    except (TypeError, ValueError):
        # A string is the ValueError half: ``dict("yes")`` fails on the pair
        # shape rather than on the type, and the sibling never meets it
        # because a string is its scalar.  Both are the same mistake here.
        raise GrammarError(
            f"refit_gauss_seidel must be a bool or a plane -> bool mapping, "
            f"got {obj!r}") from None
    _check_plane_keys(items, "refit_gauss_seidel")
    for key, value in items.items():
        if not isinstance(value, bool):
            raise GrammarError(
                f"refit_gauss_seidel[{key!r}] is {value!r}: the sweep is on or "
                "off on a plane, and a non-bool would be read for its "
                "truthiness while the config recorded the value")
    if not any(items.values()):
        raise GrammarError(
            f"{dict(items)!r} turns the sweep on nowhere, which is the encode "
            "``refit_gauss_seidel=False`` already names, byte for byte -- and "
            "the merge guard compares this field, so two parts spelling the "
            "same default two ways would refuse over bytes that agree. Pass "
            "False, or name the plane that sweeps")
    return MappingProxyType(items)


@dataclass(frozen=True)
class ActivationSource:
    """The input Hessians an export encodes against, and what to do with them.

    This is the one place the answer to "an exporter has H; now what" lives.
    ``export_checkpoint``, ``export_checkpoint_streaming`` and the experiment
    driver all take this object and call ``for_unit``, so the settings that
    shaped a checkpoint cannot drift between the library and a script -- which
    is the failure this class exists to prevent, the library path having had
    no Hessian at all while the script had a measured recipe.

    ``hessians`` maps a **unit** name to its ``[in_features, in_features]``
    second-moment matrix.  A unit name is the tensor name with one trailing
    ``.weight`` removed -- ``model.layers.0.mlp.up_proj`` -- which is what a
    forward hook on the module naturally produces (``capture_h_full.py``).
    There is deliberately no fallback lookup: a dict keyed the other way would
    partially match and encode part of the model weights-only, and an encode
    that silently falls back to RTN raises nothing and looks fine
    (``render-activations-keyed-by-qname``).  A missing key is refused.

    ``provenance`` is the capture's own record, carried into the exported
    config so an auditor can see which H shaped the bytes.  It must carry
    ``HESSIAN_IDENTITY``; anything else it holds (model, seqlen, source split)
    rides along unread.

    The defaults are the measured recipe -- see ``DEFAULT_LDLQ_SIGMA`` and
    ``DEFAULT_REFIT_OBJECTIVE``.  An objective is ``"hessian"`` (the exact
    quadratic), ``"plain"`` (no metric, the weights-only refit) or
    ``"h^ALPHA"`` for a diagonal power; ``refit_objective`` is either one of
    those, meaning every plane, or a ``{plane: objective}`` map, because the
    two planes that have a metric-aware refit were measured to want different
    ones.

    ``refit_objective_trailing`` is the same spelling for the trailing refit's
    leg only (issue #75's fair pair): inner passes minimise
    ``refit_objective``, the last refit minimises this instead, at the same
    pass count.  ``None`` is the uniform schedule -- the encode that was
    already there, byte for byte.  A trailing leg of ``"plain"`` over a
    *weighted* base leg is refused rather than encoded: the encoder reads an
    unset trailing metric as "use the base leg's", so there is no way to spell
    an un-weighted last pass, and encoding it anyway would write bytes the
    config misdescribes.  ``refit_gauss_seidel`` sweeps the LUT
    plane's block scales sequentially instead of stepping every block from one
    residual (issue #35); off is the encode that was already there.  It is
    per-plane in the same spelling (tessera#107) -- a bool for every plane, or
    ``{plane: bool}`` -- because a sweep off the LUT plane is refused rather
    than ignored, so one bool over a mixed-plane checkpoint cannot be true.
    All three ride into the exported config and the merge guard compares them.

    ``hout_diags`` maps the same unit names to each unit's output-channel
    Fisher diagonal ``[out_features]`` -- PACT Stage 1's per-Linear vector --
    and ``for_unit`` hands it to the encoder as ``row_weight``
    (``encode_unit``).  A unit it does not name is refused, as a missing H
    is. Each vector must pass ``check_row_weight`` at its original precision.
    Keep private CPU storage for a full map. An authenticated subset already
    owns immutable bytes and unit identities. Both mappings give callers
    a fresh tensor on every read. Only an indexed subset can supply the
    whole-map digest for a checkpoint. None leaves all identities unchanged.
    """

    hessians: "Mapping[str, torch.Tensor]"
    provenance: "dict"
    ldlq_sigma: "float | None" = DEFAULT_LDLQ_SIGMA
    ldlq_block: "int | Mapping[str, float]" = DEFAULT_LDLQ_BLOCK
    refit_objective: str = DEFAULT_REFIT_OBJECTIVE
    refit_reach_floor: bool = False
    refit_objective_trailing: "str | Mapping | None" = None
    refit_gauss_seidel: "bool | Mapping" = False
    hout_diags: "Mapping[str, torch.Tensor] | None" = None

    def __post_init__(self) -> None:
        # One seal and one prefetch helper per family, however many threads read first.
        object.__setattr__(self, "_seal_lock", threading.Lock())
        if isinstance(self.hessians, REFERENCE_OWNER_TYPES):
            object.__setattr__(self, "_metrics", _MetricCache())
        if not isinstance(self.provenance, dict):
            raise GrammarError(
                "an ActivationSource needs the capture's provenance dict: without "
                "it the exported config cannot say which Hessian shaped the bytes"
            )
        absent = [f for f in HESSIAN_IDENTITY if self.provenance.get(f) is None]
        if absent:
            raise GrammarError(
                f"the Hessian provenance has no {absent} -- these name the capture, "
                "and a merge guard that compares them against another part's "
                "missing values passes vacuously. Re-capture with capture_h_full.py"
            )
        sigma = self.ldlq_sigma
        if sigma is not None and (isinstance(sigma, bool) or not math.isfinite(sigma) or sigma <= 0):
            raise GrammarError(
                f"the LDLQ regulariser must be positive and finite (or None to turn LDLQ off), "
                f"got {sigma!r}"
            )
        if isinstance(self.ldlq_block, int):
            if self.ldlq_block < 1:
                raise GrammarError(f"the LDLQ block must be at least one column, got "
                                   f"{self.ldlq_block}")
        else:
            try:
                budget = dict(self.ldlq_block)
            except TypeError:
                raise GrammarError(
                    f"ldlq_block is a block width, or a budget "
                    f"{{'max_penalty': ratio}} to derive one per unit, got "
                    f"{self.ldlq_block!r}") from None
            if set(budget) != {"max_penalty"}:
                raise GrammarError(
                    f"a derived-block budget names exactly 'max_penalty' -- the "
                    f"ratio against full feedback a unit may pay -- got "
                    f"{sorted(budget)}. The floor is not a caller field here: on "
                    f"the encode_unit path it is 1 (tessera#95)")
            try:
                penalty = float(budget["max_penalty"])
            except (TypeError, ValueError):
                raise GrammarError(
                    f"max_penalty is a ratio, got {budget['max_penalty']!r}") from None
            if not penalty >= 1.0:
                raise GrammarError(
                    f"max_penalty is a ratio against full feedback and is at "
                    f"least 1.0, got {penalty}")
            if self.ldlq_sigma is None:
                raise GrammarError(
                    "a derived-block budget with LDLQ off prices nothing: the "
                    "block only exists inside the LDLQ schedule. "
                    "Pass a sigma, or drop the budget")
            object.__setattr__(self, "ldlq_block",
                               MappingProxyType({"max_penalty": penalty}))
        object.__setattr__(self, "refit_objective",
                           _coerce_refit_objective(self.refit_objective,
                                                   "refit_objective"))
        if self.refit_objective_trailing is not None:
            object.__setattr__(
                self, "refit_objective_trailing",
                _coerce_refit_objective(self.refit_objective_trailing,
                                        "refit_objective_trailing"))
        object.__setattr__(self, "refit_gauss_seidel",
                           _coerce_refit_gauss_seidel(self.refit_gauss_seidel))
        if type(self.hout_diags) is HoutDiagsSubset:
            # Keep the subset's scope when another source uses this mapping.
            subset = self.hout_diags
            object.__setattr__(self, "_hout", (subset._identities, subset.hout_diag_sha256))
        elif self.hout_diags is not None:
            frozen = {}
            for k, v in self.hout_diags.items():
                # Check before copying. A copy would resolve a lazy negation.
                _check_hout(k, v)
                frozen[k] = v.detach().to("cpu", copy=True)
            identities = {k: tensor_digest.tensor_identity(v) for k, v in frozen.items()}
            object.__setattr__(self, "hout_diags", _Copies(frozen))
            object.__setattr__(self, "_hout", (identities, _hout_digest(identities)))

    def _slice_hout(self, key: str, row_slice: "tuple[int, int] | None" = None,
                    parent_rows: "int | None" = None) -> torch.Tensor:
        """Return a private copy of ``key``'s ``hout_diag``, optionally sliced to ``(offset, count)``."""
        if key not in self._hout[0]:
            raise GrammarError(
                f"no hout_diag for {key!r}: this source weights output rows, and "
                "encoding one unit unweighted would price a different artifact")
        parent = self.hout_diags[key]
        if parent_rows is not None:
            if type(parent_rows) is not int or parent_rows <= 0:
                raise GrammarError(f"{key}: parent_rows must be a positive integer, got {parent_rows!r}")
            if parent.shape[0] != parent_rows:
                raise GrammarError(
                    f"{key}: hout_diag length {parent.shape[0]} differs from parent rows {parent_rows}")
        if row_slice is None:
            return parent
        if not isinstance(row_slice, tuple) or len(row_slice) != 2:
            raise GrammarError(f"{key}: row_slice must be a (row_offset, source_rows) tuple, got {row_slice!r}")
        offset, count = row_slice
        if type(offset) is not int or type(count) is not int or offset < 0 or count <= 0 or offset + count > parent.shape[0]:
            raise GrammarError(
                f"{key}: invalid hout_diag row_slice {row_slice!r} for {parent.shape[0]} rows")
        return parent[offset:offset + count].clone()

    def hout_identity(self, key: str, *, row_slice: "tuple[int, int] | None" = None,
                      parent_rows: "int | None" = None) -> "dict | None":
        """The digest of the unit's ``hout_diag`` (or row slice), or ``None`` when this source has none.

        Bound into every cached-unit identity beside the Hessian's, so a unit
        encoded without the weight cannot answer a request made with it, and
        the reverse.
        """
        if self.hout_diags is None:
            return None
        if row_slice is None:
            self._slice_hout(key, row_slice=None, parent_rows=parent_rows)
            identity = self._hout[0][key]
            return dict(identity, shape=list(identity["shape"]))
        from .tensor_digest import tensor_identity

        return tensor_identity(self._slice_hout(key, row_slice=row_slice, parent_rows=parent_rows))

    @staticmethod
    def unit_name(tensor_name: str) -> str:
        """The Hessian key for a tensor name: one trailing ``.weight`` removed."""
        return tensor_name.removesuffix(".weight")

    @staticmethod
    def _plane_key(scale_plane: "ScalePlaneKind | None", carries: str) -> str:
        """The config's spelling of ``scale_plane``, refusing an unstated one.

        Every per-plane setting resolves through here, so the one thing a
        caller cannot do is look a per-plane value up without saying which
        plane it is on.  ``carries`` names the setting, so the refusal says
        which one made the plane necessary.
        """
        if scale_plane is None:
            raise GrammarError(
                f"this ActivationSource carries {carries}, so it "
                "needs the scale plane the unit is actually encoded on. Pass the "
                "plane from the SAME resolved recipe the encode uses "
                "(`resolve(q256).scale_plane`), never a re-derived one: an "
                "override the encode honoured and this call did not would price a "
                "different artifact than it ships"
            )
        return _plane_name(scale_plane)

    @staticmethod
    def _objective_for_plane(obj, scale_plane: "ScalePlaneKind | None") -> str:
        """One leg's objective on ``scale_plane``: the lookup both legs share.

        A plain string applies everywhere.  A map is keyed by the plane,
        because what the refit can solve exactly is a property of the plane
        (see ``DEFAULT_REFIT_OBJECTIVE``) -- and then a caller that does not
        say which plane it is encoding on cannot be served a default, because
        the two measured answers disagree.

        Outside the default map, a missing plane is refused. Every
        refit runs under *some* objective, so there is no neutral value to
        fall back to, and another plane's entry is a measurement made
        somewhere else.  ``gauss_seidel_for`` reads an unnamed plane the other
        way, and says why.
        """
        if isinstance(obj, str):
            return obj
        key = ActivationSource._plane_key(
            scale_plane, "a per-plane refit objective")
        # Keep the legacy capture and cache settings unchanged.
        if key == "mx" and obj == DEFAULT_REFIT_OBJECTIVE:
            return "diagonal"
        if key not in obj:
            raise GrammarError(
                f"no refit objective for the {key!r} scale plane in {dict(obj)!r}. "
                f"Falling back to another plane's value would apply a measurement "
                f"made somewhere else, so the export refuses; name the plane, or "
                f"pass a single objective string to mean all of them"
            )
        return obj[key]

    def objective_for(self, scale_plane: "ScalePlaneKind | None") -> str:
        """The refit objective this unit's **scale plane** was measured with."""
        return self._objective_for_plane(self.refit_objective, scale_plane)

    def trailing_objective_for(
            self, scale_plane: "ScalePlaneKind | None") -> "str | None":
        """The trailing refit's objective on ``scale_plane``, or ``None``.

        ``None`` is the unset field, and it means the uniform schedule: every
        pass, trailing included, minimises ``objective_for`` -- the encode
        that was already there, byte for byte.
        """
        obj = self.refit_objective_trailing
        if obj is None:
            return None
        return self._objective_for_plane(obj, scale_plane)

    def gauss_seidel_for(self, scale_plane: "ScalePlaneKind | None") -> bool:
        """Whether the units on ``scale_plane`` sweep their block scales.

        A bool applies everywhere -- including to planes ``encode_linear``
        refuses it on, which is the point: a bare ``True`` still fails loudly
        off the LUT plane rather than being quietly dropped.

        A map is read the *opposite* way to ``objective_for``'s: a plane the
        map does not name is off, not a refusal.  The asymmetry is not
        carelessness, it is the difference between the two settings.  An
        objective has no neutral value -- every refit minimises something, so
        an unnamed plane would have to borrow a measurement made on another
        one.  The sweep does have one: ``False`` is this field's own default
        and is the encode that was already there, byte for byte, so an
        unnamed plane is served the default rather than another plane's
        answer.  That is what makes ``{"lut16": True}`` usable on a
        mixed-plane checkpoint (tessera#107), which is the whole point of the
        map.
        """
        flag = self.refit_gauss_seidel
        if isinstance(flag, bool):
            return flag
        key = self._plane_key(scale_plane, "a per-plane refit_gauss_seidel map")
        return bool(flag.get(key, False))

    def block_for(self, H_reg: "torch.Tensor") -> int:
        """Fit a fixed block to whole 16-column groups, or price a block at floor 1."""
        return self._block_and_cholesky(H_reg)[0]

    def _block_and_cholesky(self, H_reg: torch.Tensor) -> tuple[int, torch.Tensor | None]:
        if isinstance(self.ldlq_block, int):
            n, block = H_reg.shape[0], self.ldlq_block
            return (n if 0 < n < block and n % 16 == 0 else block), None
        from .compensate import _choose_ldl_block

        return _choose_ldl_block(H_reg, max_penalty=self.ldlq_block["max_penalty"], floor=1)

    def for_unit(self, tensor_name: str, in_features: int,
                 device: "str | torch.device" = "cpu",
                 scale_plane: "ScalePlaneKind | None" = None,
                 rotation: "RotationState" = RotationState.NONE,
                 with_diagonals: bool = False,
                 weight: "torch.Tensor | None" = None,
                 row_slice: "tuple[int, int] | None" = None,
                 parent_rows: "int | None" = None) -> dict:
        """Return the ``encode_linear`` arguments for one verified Hessian.

        The scale plane selects the base and trailing objectives and the
        Gauss-Seidel sweep. A disk-backed unit can share a verified read
        across planes. Each call still checks its own objectives.

        Both the captured and working metrics must be finite and symmetric
        with non-negative diagonals. Compute LDL, its budget and all refits
        in the working basis ``Du R^T H R Du`` (tessera#231). Fit ``Du``
        from the rotated weight. Apply regularisation after transport.
        """
        key = self.unit_name(tensor_name)
        if key not in self.hessians:
            raise GrammarError(
                f"no Hessian for {key!r}: the capture's keys must be the encoder's "
                f"unit names (tensor name minus one '.weight'). Encoding it "
                f"weights-only would raise nothing and quietly price a different "
                f"artifact, so the export refuses instead"
            )
        H_reg, ldl, hessian_diag, block, held, zero_hessian, captured = self._unit_metric(
            key, in_features, device, rotation, with_diagonals, weight, scale_plane
        )
        objective = self.objective_for(scale_plane)
        trailing = self.trailing_objective_for(scale_plane)
        # An unset trailing metric inherits the base metric (tessera#103).
        if trailing == "plain" and objective != "plain":
            raise GrammarError(
                f"refit_objective_trailing='plain' on the "
                f"{_PLANE_NAMES.get(scale_plane, scale_plane)} plane, whose "
                f"base objective is {objective!r}: the encoder has no way to "
                "un-weight one leg -- an unset trailing metric there means "
                "'use the base leg's', so the bytes would carry "
                f"{objective!r} on every pass while the config recorded "
                "'plain'. Set the base leg to 'plain' too, or name the "
                "trailing weight you want.")
        objectives = (("refit_metric", objective), ("refit_metric_trailing", trailing))
        kwargs: dict = {"refit_reach_floor": bool(self.refit_reach_floor)}
        if ldl is not None:
            kwargs["ldl"] = checked_ldl_for_encode(ldl, block, clone=True) if held else ldl
            kwargs["ldl_block"] = block
            kwargs["hessian_diag"] = hessian_diag.clone() if held else hessian_diag
        if held and "hessian" in (objective, trailing):
            H_reg = H_reg.clone()
        diagonal = None
        for field, choice in objectives:
            if choice == "hessian":
                kwargs[field] = H_reg
            elif choice == "diagonal":
                kwargs[field] = hessian_diag.clone() if held else hessian_diag
            elif choice not in (None, "plain"):
                if diagonal is None:
                    h = H_reg.diagonal()
                    if not held:
                        zero_hessian = _is_zero_hessian(captured)
                    diagonal = torch.ones_like(h) if zero_hessian else h / h.mean()
                    # Dead-column repair must not hide a nonzero capture
                    # whose entire diagonal vanished in the working dtype.
                    usable = hessian_diag.mean() > 0
                weights = diagonal.pow(float(choice.removeprefix("h^")))
                valid = (weights.isfinite() & (weights >= 0)).all()
                if not bool(valid if zero_hessian else valid & usable):
                    raise GrammarError(f"{key}: {field} {choice} must give finite non-negative weights")
                kwargs[field] = weights
        kwargs["refit_gauss_seidel"] = self.gauss_seidel_for(scale_plane)
        if self.hout_diags is not None:
            kwargs["row_weight"] = self._slice_hout(key, row_slice=row_slice, parent_rows=parent_rows)
        return kwargs

    def _unit_metric(self, key, in_features, device, rotation, with_diagonals,
                     weight, scale_plane) -> _UnitMetric:
        """Use the sealed digest before opening a payload. Membership checks owner freshness.

        Only private verified reads can supply other names, planes or rates.
        Weight-dependent metrics bypass the cache. A resident binding invalidates it.
        """
        rotation = RotationState(rotation)
        seal = self._seal()
        if not isinstance(self.hessians, REFERENCE_OWNER_TYPES):
            return self._read_metric(seal, key, in_features, device, rotation,
                                     with_diagonals, weight, scale_plane)
        device = torch.empty(0, device=device).device
        block = self.ldlq_block
        slot = (seal.units.get(key), in_features, device, rotation, self.ldlq_sigma,
                block if isinstance(block, int) else tuple(sorted(block.items())))
        with self._metrics.load_lock(slot):
            if self.hessians.resident_mapping() is not None:
                self._metrics.clear()
            elif not with_diagonals:
                metric = self._metrics.get(slot)
                if metric is not None:
                    return metric
            metric = self._read_metric(seal, key, in_features, device, rotation,
                                       with_diagonals, weight, scale_plane)
            if metric.held:
                self._metrics.put(slot, metric)
            return metric

    def _read_metric(self, seal, key, in_features, device, rotation, with_diagonals,
                     weight, scale_plane) -> _UnitMetric:
        if isinstance(self.hessians, REFERENCE_OWNER_TYPES):
            H, verified_sha256 = self.hessians._read_and_verify(key)
        else:
            H, verified_sha256 = self.hessians[key], None
        # With prefetch disabled, prove the seal inline even on a private disk read.
        use_verified = verified_sha256 if getattr(self, "_seal_memo", None) is not None else None
        self._require_sealed_unit(seal, key, H, _verified_sha256=use_verified)
        captured = H
        H = H.to(device=device, dtype=torch.float32)
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] != in_features:
            raise GrammarError(
                f"{key}: H is {tuple(H.shape)} for {in_features} input features"
            )
        rotate = rotation is not RotationState.NONE
        H = _check_metric(H, f"{key}: Hessian", captured=True, symmetrize=rotate)
        if rotate:
            H = transport_metric(H, rotation, rotation_block_for(rotation, in_features))
            H = _check_metric(H, f"{key}: transported Hessian", symmetrize=with_diagonals)
        if with_diagonals:
            from .diagonals import apply_rotation, fit_diagonals

            if weight is None:
                raise GrammarError(
                    f"{key}: with_diagonals needs the unit's weight to fit Du "
                    "in the rotated basis for metric transport (tessera#231)"
                )
            if weight.ndim != 2 or weight.shape[1] != in_features:
                raise GrammarError(
                    f"{key}: weight is {tuple(weight.shape)} for "
                    f"{in_features} input features"
                )
            rotated, _ = apply_rotation(weight, rotation)
            H = transport_metric(H, RotationState.NONE, diagonals=fit_diagonals(rotated))
            _check_metric(H, f"{key}: transported Hessian")
        from .compensate import _block_ldl, block_ldl, regularize_hessian

        held = not with_diagonals and verified_sha256 is not None
        if (not held and self.ldlq_sigma is None and self.objective_for(scale_plane) == "plain"
                and self.trailing_objective_for(scale_plane) in (None, "plain")):
            return _UnitMetric(None, None, None, None, False, None, None)
        hessian_diag = H.diagonal().contiguous()
        H_reg = regularize_hessian(H, sigma_reg=float(self.ldlq_sigma or DEFAULT_LDLQ_SIGMA))
        if not bool(H_reg.diagonal().isfinite().all()):
            raise GrammarError(f"{key}: regularised Hessian must be finite")
        ldl = block = None
        if self.ldlq_sigma is not None:
            block, C = self._block_and_cholesky(H_reg)
            ldl = block_ldl(H_reg, block) if C is None else _block_ldl(C, block)
            if (not isinstance(ldl, torch.Tensor) or ldl.shape != H_reg.shape
                    or ldl.device != H_reg.device or ldl.dtype != H_reg.dtype
                    or ldl.layout != torch.strided
                    or not ldl.is_contiguous()):
                raise GrammarError(f"{key}: block_ldl must return a contiguous {H_reg.dtype} "
                                   f"factor of shape {tuple(H_reg.shape)} on {H_reg.device}")
            ldl = checked_ldl_for_encode(ldl, block)
        return _UnitMetric(H_reg, ldl, hessian_diag, block, held,
                           _is_zero_hessian(captured) if held else None, None if held else captured)

    def with_ldlq_sigma(self, ldlq_sigma: "float | None") -> "ActivationSource":
        """This source at another LDLQ regulariser, in ``from_capture``'s spelling.

        The same effective value returns ``self``. A sibling shares the opened
        Hessians, row weights and metric cache, whose key holds the sigma. It
        digests nothing here, and the first of the two to seal seals for both
        (tessera#3157, tessera#3184).
        """
        sibling = replace(self, ldlq_sigma=_ldlq_sigma_setting(ldlq_sigma), hout_diags=None)
        if sibling.ldlq_sigma == self.ldlq_sigma:
            return self
        for name, value in vars(self).items():
            if name != "ldlq_sigma":
                object.__setattr__(sibling, name, value)
        object.__setattr__(sibling, "_seal_root", getattr(self, "_seal_root", self))
        return sibling

    @classmethod
    def from_capture(cls, path, *, resident_hessians=None, canonical_capture=None,
                     **settings) -> "ActivationSource":
        """Load a legacy H payload or bounded canonical references at ``settings``.

        Every driver that offers a ``--hessian`` flag comes through here, so
        the one thing they cannot disagree about is what a capture file means:
        ``H`` keyed by unit name, the capture's own provenance carried forward
        with the file's path stamped on it (a reader needs to know *which*
        file, not only which text), and the measured recipe filling in every
        setting the caller left out.  ``ldlq_sigma`` below zero is spelled by
        the CLIs as "LDLQ off" and lands here as ``None``.

        A ``*.collection.references.json`` binds disjoint existing reference
        documents; a single ``*.references.json`` keeps its original contract.
        ``resident_hessians`` binds a reference document's commitments to
        tensors the caller already holds, so a producer that just wrote those
        commitments neither re-digests the population to seal nor reads every
        unit back to consume it (tessera#440).  ``canonical_capture`` is the
        producer's ``(schema, source)`` pair for the calibration cache that a
        reference binds (``hessian_capture.ReferenceHessians``); a reference
        refuses without it.  The owner is closed here if anything after opening
        it raises: a caller cannot register an owner it was never handed, so
        this call is the only place that can.
        """
        import torch as _torch

        owner = None
        if str(path).endswith('.collection.references.json'):
            from .hessian_capture import ReferenceHessianCollection
            owner = ReferenceHessianCollection(path, canonical_capture=canonical_capture)
        elif str(path).endswith('.references.json'):
            from .hessian_capture import ReferenceHessians
            owner = ReferenceHessians(path, canonical_capture=canonical_capture)
        elif resident_hessians is not None:
            raise GrammarError(
                f"{path} is not a reference capture, so resident_hessians has "
                "nothing to bind to: it binds caller-owned tensors to the "
                "commitments a '.references.json' document holds, and a legacy "
                "payload carries the tensors themselves")
        try:
            return cls._from_capture_payload(path, owner, resident_hessians, settings)
        except BaseException:
            if owner is not None:
                owner.close()
            raise

    @classmethod
    def _from_capture_payload(cls, path, owner, resident_hessians,
                              settings) -> "ActivationSource":
        """Read the payload and build the source, once the owner exists.

        Split out so ``from_capture`` has exactly one place that closes an
        owner whose construction did not finish.
        """
        import torch as _torch

        if owner is not None:
            if resident_hessians is not None:
                owner.bind_resident(resident_hessians)
            payload = {'H': owner, 'provenance': owner.provenance}
        else:
            payload = _torch.load(str(path), map_location="cpu", weights_only=False)
        if "H" not in payload:
            raise GrammarError(
                f"{path} carries no 'H': a capture payload is "
                "{'H': {unit: [cols, cols]}, 'provenance': {...}}")
        # A held-out capture is written by the same tool, in the same shape,
        # carrying the *same* three ``HESSIAN_IDENTITY`` fields -- on purpose,
        # so a scorer can prove the two halves are one split.  That makes it
        # indistinguishable from the fit capture to every guard downstream:
        # hand it here and the bytes would be shaped by the rows they are
        # later scored on, and the identity stamped on the artifact would name
        # the fit capture.  The marker is machine-readable because the file's
        # ``role`` field is prose and no guard reads prose.  Absent means a
        # capture written before the marker existed, which is a fit capture.
        role = (payload.get("provenance") or {}).get("hessian_role")
        if role is not None and role != "fit":
            raise GrammarError(
                f"{path} is a {role!r} Hessian and must not shape bytes: it "
                "carries the fit capture's identity fields by design, so an "
                "encode against it would be stamped with the fit capture's "
                "identity and scored on the rows it was fitted to. Load it "
                "directly for scoring; pass the fit capture here.")
        sigma = _ldlq_sigma_setting(settings.pop("ldlq_sigma", DEFAULT_LDLQ_SIGMA))
        return cls(
            hessians=payload["H"],
            provenance=dict(payload.get("provenance") or {}, path=str(path)),
            ldlq_sigma=sigma, **settings,
        )

    def _sealed_identity(self) -> dict:
        """The provenance fields the seal covers, read live."""
        identity = {field: self.provenance.get(field) for field in HESSIAN_IDENTITY}
        identity.update({field: self.provenance.get(field) for field in CAPTURE_CONTEXT})
        return identity

    def _seal(self) -> _CaptureSeal:
        """Digest the capture once, on first read, and keep what was digested.

        The digest's construction is the one the #214 exporter stamped on every
        activation-aware part already on disk -- identity JSON, then per unit
        the name and its ``tensor_identity`` -- and must not move, or a
        re-export from the same capture would refuse to merge with them.
        """
        sealed = getattr(self, "_capture_seal", None)
        if sealed is not None:
            return sealed
        root = getattr(self, "_seal_root", self)
        if root is not self:
            sealed = root._seal()
            for name in _SEAL_STATE:
                if hasattr(root, name):
                    object.__setattr__(self, name, getattr(root, name))
            return sealed
        with self._seal_lock:
            return getattr(self, "_capture_seal", None) or self._take_seal()

    def _take_seal(self) -> _CaptureSeal:
        """Seal under ``_seal_lock``. Publish the seal after its memo and helper."""
        import copy

        from .tensor_digest import tensor_identity

        identity = self._sealed_identity()
        from .hessian_capture import v1_seal_header
        if isinstance(self.hessians, REFERENCE_OWNER_TYPES):
            self.hessians.require_provenance(self.provenance)
        prefetch = _resolve_seal_prefetch()
        memo: dict = {}
        if isinstance(self.hessians, REFERENCE_OWNER_TYPES):
            units = self.hessians.committed_units()
        else:
            # The plain mapping digests every unit here anyway; the digest
            # is kept beside the tensor's signature and fingerprint so the
            # consumer need not stage and hash it a second time.
            from .tensor_digest import host_fingerprint

            units = {}
            for name in sorted(self.hessians):
                H = self.hessians[name]
                value = H.detach().cpu().contiguous()
                sha256 = tensor_identity(value)["sha256"]
                units[name] = sha256
                if prefetch:
                    memo[name] = _UnitDigest(_tensor_signature(H),
                                             host_fingerprint(value), sha256)
        digest = hashlib.sha256()
        digest.update(v1_seal_header(identity))
        for name in sorted(units):
            unit_sha256 = units[name]
            digest.update(b"\0" + name.encode() + b"\0")
            digest.update(unit_sha256.encode())
        sealed = _CaptureSeal(digest.hexdigest(),
                              MappingProxyType(copy.deepcopy(identity)),
                              MappingProxyType(units), frozenset(units))
        if prefetch:
            self._start_seal_prefetch(memo, sorted(units))
        object.__setattr__(self, "_capture_seal", sealed)
        return sealed

    def _start_seal_prefetch(self, memo: dict, roster: list) -> None:
        """Keep ``memo`` and, over a resident population, fill it ahead.

        The seal names what the encoder may consume; this is what lets the
        encoder consume it without stopping.  ``tensor_identity`` of a 64 MiB
        H is a stage to host and a sha256 -- most of a second on the encode
        thread with the GPU idle behind it, once per unit, at the head of
        every batch (the campaign's memo makes it once, not once per rate).
        A plain mapping was digested by ``_seal`` already and ``memo``
        arrives full.  A checked reference owner sealed from its commitments
        and holds resident tensors (``bind_resident``): those are digested
        here on a daemon thread, in roster order, which is the order a
        campaign consumes them.  Off disk, nothing is prefetched: each
        consumption loads its own payload and digests that.
        ``TESSERA_SEAL_PREFETCH=0`` keeps the inline digest, which is the
        control an A/B measures against.
        """

        lock = threading.Lock()
        stop = threading.Event()
        object.__setattr__(self, "_seal_memo", memo)
        object.__setattr__(self, "_seal_memo_lock", lock)
        object.__setattr__(self, "_seal_prefetch_stop", stop)
        object.__setattr__(self, "_seal_prefetch_thread", None)
        if not isinstance(self.hessians, REFERENCE_OWNER_TYPES):
            return
        owner = weakref.ref(self.hessians)
        if self.hessians.resident_mapping() is None:
            return

        def read_units():
            held = owner()
            return None if held is None else held.resident_mapping()

        thread = threading.Thread(
            target=_prefetch_seal_digests,
            args=(read_units, roster, memo, lock, stop),
            name="tessera-seal-prefetch", daemon=True)
        object.__setattr__(self, "_seal_prefetch_thread", thread)
        thread.start()

    def wait_seal_prefetch(self, timeout: "float | None" = None) -> None:
        """Wait for the helper, if one runs, to finish its roster."""
        thread = getattr(getattr(self, "_seal_root", self), "_seal_prefetch_thread", None)
        if thread is not None:
            thread.join(timeout)

    def stop_seal_prefetch(self) -> None:
        """Stop the helper, if one runs, and wait for it; the memo stays."""
        root = getattr(self, "_seal_root", self)
        stop = getattr(root, "_seal_prefetch_stop", None)
        thread = getattr(root, "_seal_prefetch_thread", None)
        if stop is not None:
            stop.set()
        if thread is not None:
            thread.join()

    def _unit_digest(self, key: str, H) -> str:
        """The content digest of ``H`` as it is about to be consumed.

        From the seal memo when ``H`` is the tensor the memo digested -- same
        signature, and its bytes re-read on the device fingerprint to what
        was hashed -- otherwise ``tensor_identity`` inline, as before, and
        the answer is memoised for the next consumption of the same tensor.
        """
        from .tensor_digest import tensor_identity

        memo = getattr(self, "_seal_memo", None)
        if memo is None:
            return tensor_identity(H)["sha256"]
        lock = self._seal_memo_lock
        signature = _tensor_signature(H)
        with lock:
            entry = memo.get(key)
        if entry is not None and entry.signature == signature:
            if device_fingerprint(H) == entry.fingerprint:
                return entry.sha256
        value = H.detach().cpu().contiguous()
        from .tensor_digest import host_fingerprint

        sha256 = tensor_identity(value)["sha256"]
        with lock:
            memo[key] = _UnitDigest(signature, host_fingerprint(value), sha256)
        return sha256

    def _require_sealed_roster(self, seal: _CaptureSeal) -> None:
        """Check live keys only for mutable mappings. Reference owners fix their roster at load."""
        reference = isinstance(self.hessians, REFERENCE_OWNER_TYPES)
        if reference:
            self.hessians.require_provenance(self.provenance)
        identity = self._sealed_identity()
        if identity != dict(seal.identity):
            moved = sorted(f for f in identity if identity[f] != seal.identity[f])
            raise GrammarError(
                f"the capture's provenance moved after it was sealed: {moved} "
                f"differ from what capture_sha256 {seal.sha256[:16]}... covers. "
                f"A config carrying the edited fields beside the old seal would "
                f"misdescribe the bytes; build a fresh ActivationSource over the "
                f"capture as it now is")
        if not reference and (names := set(self.hessians)) != seal.unit_names:
            gained = sorted(names - seal.unit_names)
            lost = sorted(seal.unit_names - names)
            raise GrammarError(
                f"the Hessian mapping's roster moved after it was sealed: "
                f"gained {gained}, lost {lost}. capture_sha256 "
                f"{seal.sha256[:16]}... names the capture as first read, and a "
                f"config stamped with it would not describe this mapping; build "
                f"a fresh ActivationSource over the mapping as it now is")

    def _require_sealed_unit(
        self, seal: _CaptureSeal, key: str, H, *, _verified_sha256: "str | None" = None
    ) -> None:
        """Refuse to hand the encoder an H the published seal does not cover.

        One unit's content digest per unit consumed -- the same
        ``tensor_identity`` the cache intake already pays for that unit --
        never the whole capture again.  This is where the bytes are decided,
        so this is where a stale seal is refused (rule 5): an H edited in
        place or swapped in the mapping after the seal would otherwise shape
        bytes under a config that names the capture it was not.

        The digest need not be taken on this thread, or now: ``_unit_digest``
        serves the one the seal prefetch took over the same tensor, provided
        the tensor's bytes, re-read here, fingerprint to what was hashed.
        An edit between the two reads changes the fingerprint and the unit
        is digested inline; the comparison against the seal is the same
        either way.
        """
        expected = seal.units.get(key)
        if expected is None:
            raise GrammarError(
                f"{key!r} is not in the sealed capture: the Hessian mapping "
                f"gained it after capture_sha256 {seal.sha256[:16]}... was "
                f"taken, so bytes shaped by it would ship under a seal that "
                f"never covered it. Build a fresh ActivationSource over the "
                f"mapping as it now is")
        actual = _verified_sha256 if _verified_sha256 is not None else self._unit_digest(key, H)
        if actual != expected:
            raise GrammarError(
                f"{key!r}: the Hessian about to shape this unit digests to "
                f"{actual[:16]}... but the sealed capture "
                f"(capture_sha256 {seal.sha256[:16]}...) covered "
                f"{expected[:16]}... -- it was edited in place or replaced in "
                f"the mapping after the seal was taken. The seal names what "
                f"shaped the bytes, so this source refuses; build a fresh "
                f"ActivationSource over the capture as it now is")

    def capture_sha256(self) -> str:
        """Seal the capture this source holds: content plus effective identity.

        The three ``HESSIAN_IDENTITY`` token fields cannot tell two captures
        of one token prefix apart when only the sequence layout differs
        (tessera#214), and no token metadata can tell two H populations apart
        at all.  This digest can: it covers the identity fields, the
        ``CAPTURE_CONTEXT`` provenance (model, sequence layout, source), and
        the per-unit H content itself, through ``tensor_digest.tensor_identity``
        -- the same digest mechanism the exact-unit cache already seals H
        with.  Stamped into ``config_block()['hessian']['capture_sha256']``
        and compared by the legacy part-merge guard. Compute it once per source.
        Cache intake uses the same digest for each unit.

        Once is the point, and it is also the hazard (tessera#302): the
        mapping and its tensors are the caller's, and ``for_unit`` reads them
        live.  So the seal is taken on the FIRST read -- by this method or by
        ``for_unit``, whichever comes first -- and from then on every unit
        ``for_unit`` hands the encoder is digested and proved against it, and
        this method proves the identity fields and the unit roster before
        returning the memo.  The capture is never re-digested whole; what
        the seal certifies is exactly the H each unit was encoded against.
        """
        seal = self._seal()
        self._require_sealed_roster(seal)
        return seal.sha256

    def reference_binding(self) -> "dict | None":
        """The canonical source commitment for opt-in indexed H inputs."""
        return self.hessians.binding() if isinstance(self.hessians, REFERENCE_OWNER_TYPES) else None

    def config_block(self, *, seal: bool = True) -> dict:
        """The ``activation_aware`` block the exported config records.

        Every field here is compared by the merge guard, and the whole block
        is what tells a reader that these bytes are **not** reproducible from
        the weights alone.  ``hessian`` is the capture's own provenance with
        the sealed ``capture_sha256`` stamped beside it, because the three
        token fields alone cannot certify two captures identical (#214).
        ``seal=False`` (an export bound by size, tessera#3157) states the
        provenance alone and digests no H.
        """
        block = self._unit_config_block(seal=seal)
        if self.hout_diags is not None:
            if self._hout[1] is None:
                raise GrammarError("whole-checkpoint hout_diag_sha256 requires a trusted hout_diags index")
            block["hout_diag_sha256"] = self._hout[1]
        return {
            **block,
            "note": "encoder-side only: the wire, the decoder and the lane are "
                    "unchanged, but this encode is not reproducible from the "
                    "weights alone -- it needs this Hessian.",
        }

    def _unit_config_block(self, *, seal: bool = True) -> dict:
        """A cache key binds the unit's own vector separately from these shared settings.

        ``seal=False`` omits ``capture_sha256``, so no H is digested (tessera#3157).
        """
        return {
            "ldlq_sigma": self.ldlq_sigma,
            # An int is written as the int it always was, so a stated-block
            # export's config is byte for byte what it was before budgets
            # existed.  A budget is written as its own dict: the merge guard
            # already compares this field, and two parts built against the same
            # Hessian identity (compared beside it) under the same budget chose
            # the same block for every unit, because the choice is a
            # deterministic function of exactly those two things.
            "ldlq_block": (self.ldlq_block if isinstance(self.ldlq_block, int)
                           else dict(self.ldlq_block)),
            "refit_objective": (self.refit_objective
                                if isinstance(self.refit_objective, str)
                                else dict(self.refit_objective)),
            "refit_objective_trailing": (
                None if self.refit_objective_trailing is None
                else self.refit_objective_trailing
                if isinstance(self.refit_objective_trailing, str)
                else dict(self.refit_objective_trailing)),
            "refit_reach_floor": bool(self.refit_reach_floor),
            # The whole map, not the value at the plane this part happened to
            # use: two parts of one checkpoint sit on different planes and
            # must record the same setting, which is what lets the guard
            # compare them at all (tessera#107).
            "refit_gauss_seidel": (bool(self.refit_gauss_seidel)
                                   if isinstance(self.refit_gauss_seidel, bool)
                                   else dict(self.refit_gauss_seidel)),
            "hessian": dict(self.provenance, **({"capture_sha256": self.capture_sha256()} if seal else {})),
        }


def _check_hessian_diag(
    diag: object, cols: int, *, name: str = ""
) -> torch.Tensor:
    """Validate a per-column input-Hessian diagonal: one rule, one home."""
    prefix = f"{name}: " if name else ""
    if (
        not isinstance(diag, torch.Tensor)
        or diag.ndim != 1
        or diag.shape[0] != cols
    ):
        raise GrammarError(
            f"{prefix}hessian_diag must be a 1-D tensor of length {cols}, got "
            f"{tuple(diag.shape) if isinstance(diag, torch.Tensor) else type(diag).__name__}"
        )
    if diag.is_neg():
        raise GrammarError(
            f"{prefix}hessian_diag is a lazily negated view; resolve_neg() it before encoding"
        )
    if not diag.is_floating_point():
        raise GrammarError(
            f"{prefix}hessian_diag must be a real floating-point tensor, got {diag.dtype}"
        )
    return diag


def _check_full_refit_metric(
    metric: object, cols: int, *, name: str = "", field: str = "refit_metric"
) -> "torch.Tensor | None":
    """Validate a 2-D ``[cols, cols]`` refit metric and return its diagonal, or ``None``."""
    if not (isinstance(metric, torch.Tensor) and metric.ndim == 2 and metric.shape == (cols, cols)):
        return None
    prefix = f"{name}: " if name else ""
    if metric.is_neg():
        raise GrammarError(
            f"{prefix}{field} is a lazily negated view; resolve_neg() it before encoding"
        )
    if not metric.is_floating_point():
        raise GrammarError(
            f"{prefix}{field} must be a real floating-point tensor, got {metric.dtype}"
        )
    _check_metric(metric.float(), f"{prefix}{field}")
    return metric.diagonal()


def column_importance_tensor(
    weight: torch.Tensor,
    *,
    ldl: "torch.Tensor | None",
    ldl_block: int,
    hessian_diag: "torch.Tensor | None" = None,
    refit_metric: "torch.Tensor | None" = None,
    row_weight: "torch.Tensor | None" = None,
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
) -> "tuple[torch.Tensor, torch.Tensor] | None":
    """Compute ``(scores[cols], d_col[cols])`` in float64 for 2D Kronecker-Fisher column ranking (#2948).

    Scores column ``j`` by ``H[j, j] * sum_i row_weight[i] * W_eff[i, j]^2`` in
    the encoder's working basis (falling back to ``H[j, j] * ||W_eff[:, j]||_2^2``
    when ``row_weight`` is ``None`` or constant, and with ``W_eff = rotated / su``
    when ``with_diagonals`` is set so the source-space row gauge ``sv`` cancels).
    ``row_weight`` is peak-normalised in float64 before weighting squared FP64
    weights so positive rescaling and extreme magnitudes cannot overflow or
    underflow.  Returns ``None`` when no input-Hessian diagonal is available
    (uncalibrated ``ldl=None``, or bare ``ldl`` without ``hessian_diag`` and
    without a 2-D ``refit_metric``) or when ``ldl``/``ldl_block`` shape
    validation belongs to ``encode_units``.
    """
    if ldl is None or weight.ndim != 2:
        return None
    cols = int(weight.shape[1])
    if (
        cols == 0
        or not isinstance(ldl_block, int)
        or isinstance(ldl_block, bool)
        or ldl_block < 1
        or cols % ldl_block != 0
        or not isinstance(ldl, torch.Tensor)
        or ldl.shape != (cols, cols)
    ):
        return None
    full_metric_diag = _check_full_refit_metric(refit_metric, cols)
    if hessian_diag is not None:
        diag = _check_hessian_diag(hessian_diag, cols)
    elif full_metric_diag is not None:
        diag = full_metric_diag
    else:
        return None
    rw = check_row_weight(row_weight, int(weight.shape[0]))
    rotation = RotationState(rotation)
    if rotation is not RotationState.NONE or with_diagonals:
        from .diagonals import apply_rotation, fit_diagonals

        rotated, _ = apply_rotation(weight, rotation)
        if with_diagonals:
            fitted = fit_diagonals(rotated)
            w_eff = (
                rotated.to(torch.float64)
                / fitted.su.to(device=rotated.device, dtype=torch.float64).unsqueeze(0)
            )
        else:
            w_eff = rotated
    else:
        w_eff = weight
    w_sq = w_eff.to(torch.float64).square()
    if rw is not None:
        rw_norm = (rw / rw.max()).to(device=w_eff.device, dtype=torch.float64)
        w_energy = (w_sq * rw_norm.unsqueeze(1)).sum(dim=0)
    else:
        w_energy = w_sq.sum(dim=0)
    d_col = diag.detach().to(device=w_eff.device, dtype=torch.float64)
    return d_col * w_energy, d_col


def validate_column_importance_scores(
    scores_host: "list[float]",
    diag: torch.Tensor,
    *,
    diag_ok: "bool | None" = None,
) -> "list[float] | None":
    """Validate host-copied scores: fail closed on bad ``hessian_diag``, yield on non-finite weights or zero signal."""
    ok = bool((diag.isfinite() & (diag >= 0)).all()) if diag_ok is None else bool(diag_ok)
    if not ok:
        raise GrammarError("hessian_diag must contain finite non-negative values")
    if not all(math.isfinite(s) and s >= 0.0 for s in scores_host):
        return None
    if not any(s > 0.0 for s in scores_host):
        return None
    return scores_host


def column_importance_scores(
    weight: torch.Tensor,
    *,
    ldl: "torch.Tensor | None",
    ldl_block: int,
    hessian_diag: "torch.Tensor | None" = None,
    refit_metric: "torch.Tensor | None" = None,
    row_weight: "torch.Tensor | None" = None,
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
) -> "list[float] | None":
    """Host float list of 2D Kronecker-Fisher ``H_jj * sum_i hout_i W_ij^2`` column scores, or ``None``."""
    computed = column_importance_tensor(
        weight,
        ldl=ldl,
        ldl_block=ldl_block,
        hessian_diag=hessian_diag,
        refit_metric=refit_metric,
        row_weight=row_weight,
        rotation=rotation,
        with_diagonals=with_diagonals,
    )
    if computed is None:
        return None
    scores_t, d_col = computed
    return validate_column_importance_scores(scores_t.detach().cpu().tolist(), d_col)
