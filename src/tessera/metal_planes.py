"""Apple Silicon Metal prepared planes (unattested, tessera#2567).

The window wire's BODY, tables and scales as read-only NumPy arrays, ready for a Metal
kernel to bind.  Nothing here executes on a GPU and nothing re-quantizes: ``words`` are
the bytes ``compact_prep.prepare_window_compact`` / ``prepare_window_lut_compact`` make
(the tile-word layout of ``window_layout``), and the decode tables are the rows
``unit_codec.served_table_row`` serves, held once per distinct row in a model-wide
:class:`MetalTableBank` (tessera#2560).  ``metal_reference`` is the independent oracle.

No ``mlx``, ``triton`` or ``vllm`` import: a Mac without them prepares and checks planes.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import platform
import sys
from importlib.machinery import PathFinder
from typing import Mapping, Sequence

import numpy as np

from .compact_prep import (
    parse_compact_expert, prepare_window_compact, prepare_window_lut_compact,
)
from .errors import GrammarError
from .fp8 import POSITIVE_FINITE_E4M3FN
from .lane_planes import require_no_post_decode_transforms
from .manifest import ScalePlaneKind
from .serving.contract import cached_serving_contract
from .serving.dispatch_spec import MOE_SHARD_PROJECTIONS
from .table_plan import routed_table_plan
from .unit_codec import parse_compact_wire, served_table_row, served_table_sha256
from .window_layout import TILE_ROWS, WINDOW_GEMM_RATE_MAX, tiled_rows
from .wire_recipes import WireRecipe

#: The routed projections, in the one order a stack stores them.
ROUTED_PROJECTIONS = tuple(MOE_SHARD_PROJECTIONS.values())
ALIGN = 16
_WORD_ALIGN = ALIGN // 4
#: The weight rows a Metal kernel reads at a time, at most: the NAX and P1 tile (``metal_ops`` ``tn``).
#: A unit's last tile may be cut to whole ``TAIL_ROWS // arity`` code rows, and an E2M1 unit's is
#: (tessera#2695), so every kernel reads the cut tile in whole items.
TAIL_ROWS = 128


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def metal_host_info() -> "dict[str, object]":
    """What this host is; ``mlx`` is looked for and never imported."""
    mlx = importlib.util.find_spec("mlx")
    core = mlx is not None and PathFinder.find_spec("mlx.core", mlx.submodule_search_locations) is not None
    return {"platform": sys.platform, "machine": platform.machine(),
            "is_apple_silicon": is_apple_silicon(), "mlx_available": core}


# ---------------------------------------------------------------------------
# what the contract admits
# ---------------------------------------------------------------------------


def served_metal_formats() -> "dict[str, dict]":
    """Every ``tessera_wire`` format the contract serves, by family.

    The wire a plane may come from is read here and nowhere else: its grid, body, span,
    plane, window width, code arity and allowable run tables are the contract's, never a
    list this module restates.  Encoder-only wire keys (``seed``, ``sigma``,
    ``channel_sigma``) are not checked here because the materialized window table is
    carried on the wire's ``ALPHABET`` plane.
    """
    out = {}
    for fmt in cached_serving_contract()["formats"]:
        if fmt["kind"] != "tessera_wire":
            continue
        allow = fmt["allowable_rungs"]
        wire = allow["wire"]
        run_tables = frozenset(tuple(int(r) for r in run) for run in allow["run_tables"])
        out[fmt["family"]] = {
            "family": fmt["family"], "grid": fmt["grid"], "body": wire["body"], "span": wire["span"],
            "plane": wire["plane"], "window_bits": wire["window_bits"],
            "code_arity": int(allow["code_arity"]), "run_tables": run_tables,
            "max_rate": max(max(run) for run in run_tables)}
    return out


def _format_of(metadata, name: str) -> dict:
    """The contract format of a parsed wire, or a refusal that names what is absent."""
    manifest = metadata.manifest
    recipe = WireRecipe(body=metadata.body, span=metadata.span, scale_plane=manifest.scale_plane.kind,
                        window_bits=int(manifest.window_bits)).to_config()
    shape = (metadata.grid.name, recipe["body"], recipe["span"], recipe["plane"], recipe["window_bits"])
    for fmt in served_metal_formats().values():
        if shape == (fmt["grid"], fmt["body"], fmt["span"], fmt["plane"], fmt["window_bits"]):
            require_no_post_decode_transforms(
                release_positions=metadata.release_positions, diagonals=metadata.has_diagonals,
                rotation=metadata.rotation)
            return fmt
    raise GrammarError(
        f"{name}: (grid, body, span, plane, window_bits) = {shape} is in no served format "
        f"of the contract; the Metal planes serve {sorted(served_metal_formats())}")


# ---------------------------------------------------------------------------
# aligned storage and the shared table bank
# ---------------------------------------------------------------------------


def _empty_aligned(shape, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    n = int(np.prod(shape, dtype=np.int64))
    raw = np.empty(n * dtype.itemsize + ALIGN - 1, np.uint8)
    start = -raw.ctypes.data % ALIGN
    return raw[start:start + n * dtype.itemsize].view(dtype).reshape(shape)


def _align16(arr: np.ndarray) -> np.ndarray:
    """``arr`` as C-contiguous storage that starts on a 16-byte boundary."""
    arr = np.ascontiguousarray(arr)
    if arr.ctypes.data % ALIGN == 0:
        return arr
    out = _empty_aligned(arr.shape, arr.dtype)
    out[...] = arr
    return out


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr = _align16(arr)
    arr.flags.writeable = False
    return arr


def _table_dtype(grid_name: str) -> np.dtype:
    return np.dtype(np.int16 if grid_name == "BF16" else np.uint8)


class MetalTableBank:
    """The decode tables of a model, one read-only 16-byte-aligned row per distinct table.

    Keyed by ``unit_codec.served_table_sha256``: equal keys are equal bytes, so an
    expert, a projection or a layer that decodes through the same table reads the same row.
    """

    def __init__(self) -> None:
        self._rows: "dict[str, np.ndarray]" = {}

    def intern(self, metadata) -> str:
        row = served_table_row(metadata).numpy()
        key = served_table_sha256(metadata)
        held = self._rows.get(key)
        if held is None:
            self._rows[key] = _frozen(row)
        elif held.dtype != row.dtype or not np.array_equal(held.view(np.uint8), row.view(np.uint8)):
            raise GrammarError(f"table {key}: a second table with these bytes' key differs from the held one")
        return key

    def get(self, key: str) -> np.ndarray:
        try:
            return self._rows[key]
        except KeyError:
            raise GrammarError(f"table_key {key!r} is not in the table bank") from None

    def keys(self) -> "tuple[str, ...]":
        return tuple(self._rows)

    def __contains__(self, key) -> bool:
        return key in self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def total_bytes(self) -> int:
        return sum(row.nbytes for row in self._rows.values())


# ---------------------------------------------------------------------------
# the planes
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class MetalPlanes:
    """One dense role unit, or one vocabulary unit, as the kernel reads it."""

    family: str
    grid_name: str
    arity: int
    window_bits: int
    rows: int
    cols: int
    code_rows: int
    words: np.ndarray            # int32 [rows_p * tile_words / 512], the tile-word BODY (the last tile may be cut)
    tile_words: int
    n_tiles: int
    rows_p: int
    perm: np.ndarray             # int32 [cols]: permuted column -> original column
    runs: np.ndarray             # int32 [n_runs, 4]: (rate, col0, ncols, word0), permuted columns
    initial_state: np.ndarray    # int32 [cols], original column order
    row_offset: int
    table_key: str
    row_scale: "np.ndarray | None" = None    # CHANNEL: float32 [rows]
    scale_plane: "np.ndarray | None" = None  # LUT: uint8 [cols // half * (rows // 2)]
    scale_lut: "np.ndarray | None" = None    # LUT: uint8 [16]
    global_scale: "float | None" = None      # LUT
    half: "int | None" = None                # LUT


@dataclasses.dataclass(frozen=True, eq=False)
class MetalFusedUnit:
    """A ``tessera.fused`` container's members, in container order: one family and width, a rung each."""

    roles: "tuple[tuple[str, MetalPlanes], ...]"

    def __post_init__(self) -> None:
        if not self.roles:
            raise GrammarError("a fused unit holds at least one role")
        names = [name for name, _ in self.roles]
        if len(set(names)) != len(names):
            raise GrammarError(f"fused roles duplicate name(s): {names}")
        if len({(planes.family, planes.cols) for _, planes in self.roles}) != 1:
            raise GrammarError(
                f"fused roles disagree on (family, cols): {[(n, p.family, p.cols) for n, p in self.roles]}; "
                "a fused module's roles share both (FUSED_MODULE_FIELDS)")


@dataclasses.dataclass(frozen=True, eq=False)
class MetalRoutedProjection:
    """One routed projection: every expert's planes, one allocation for all the words.

    ``experts[e].words`` is a view of ``words[word_offsets[e]:]``; each expert starts on a
    16-byte boundary and the words between its end and the next start are zero.
    """

    experts: "tuple[MetalPlanes, ...]"
    words: np.ndarray            # int32, every expert's words
    word_offsets: np.ndarray     # int64 [E + 1]

    @property
    def pad_words(self) -> "tuple[int, ...]":
        """The zero words after each expert's own (a cut last tile can leave two)."""
        return tuple(int(stop - start) - planes.words.size
                     for planes, start, stop in zip(self.experts, self.word_offsets, self.word_offsets[1:]))


@dataclasses.dataclass(frozen=True, eq=False)
class MetalRoutedStack:
    """A routed layer: ``gate_proj``, ``up_proj``, ``down_proj`` and the tables they share.

    ``table_plan`` is ``table_plan.routed_table_plan`` over the experts' table keys and
    ``table_keys[p]`` the keys projection ``p`` holds: one for a projection whose experts
    share a table, one per expert otherwise, and the owner's when it reads an earlier
    projection's.
    """

    projections: "tuple[MetalRoutedProjection, ...]"
    table_plan: "tuple[tuple[int, int], ...]"
    table_keys: "tuple[tuple[str, ...], ...]"

    @property
    def gate_up_lockstep(self) -> bool:
        gate, up = self.projections[0], self.projections[1]
        return all(np.array_equal(g.perm, u.perm) and np.array_equal(g.runs, u.runs)
                   for g, u in zip(gate.experts, up.experts))


@dataclasses.dataclass(frozen=True, eq=False)
class MetalTiedVocab:
    """``embed_tokens`` and ``lm_head`` as one allocation."""

    planes: MetalPlanes


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def _array(name, value, dtype, ndim, shape=None):
    dtype = np.dtype(dtype)
    # an exact ndarray: a subclass can change what a check reads (a MaskedArray reduces over its unmasked entries only)
    if not (type(value) is np.ndarray and value.dtype == dtype and value.ndim == ndim
            and value.flags.c_contiguous):
        raise GrammarError(f"{name}: expected a {ndim}-D C-contiguous {dtype.name} ndarray")
    if value.ctypes.data % ALIGN:
        raise GrammarError(f"{name}: not 16-byte aligned (address % 16 = {value.ctypes.data % ALIGN})")
    if shape is not None and value.shape != tuple(shape):
        raise GrammarError(f"{name}: shape {value.shape}, expected {tuple(shape)}")
    return value


def _int(name, value, low=None):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise GrammarError(f"{name}: expected an integer, got {type(value).__name__}")
    if low is not None and value < low:
        raise GrammarError(f"{name}: {value} is below {low}")
    return int(value)


def _check_runs(runs: np.ndarray, cols: int, tile_words: int, *,
                max_rate: int, run_tables: "frozenset[tuple[int, ...]]", family: str) -> None:
    if runs.shape[0] == 0 or runs.shape[1] != 4:
        raise GrammarError(f"runs: shape {runs.shape}, expected (n_runs >= 1, 4)")
    col0 = word0 = prev_rate = 0
    rates = []
    for rate, c0, n, w0 in runs.tolist():
        if not prev_rate < rate <= max_rate:
            raise GrammarError(
                f"runs: rate {rate} must rise strictly above {prev_rate} and stay within "
                f"1..{max_rate} for {family}")
        if c0 != col0 or n < 1:
            raise GrammarError(f"runs: columns must tile 0..{cols} in order; run at {c0} holds {n}, expected start {col0}")
        if w0 != word0:
            raise GrammarError(f"runs: word0 {w0} of the rate-{rate} run, expected {word0}")
        rates.append(rate)
        prev_rate, col0, word0 = rate, col0 + n, word0 + n * (TILE_ROWS // 32) * rate
    if tuple(rates) not in run_tables:
        raise GrammarError(f"runs: rate table {tuple(rates)} is not in the contract's run_tables for {family}")
    if col0 != cols:
        raise GrammarError(f"runs: cover {col0} columns, the unit has {cols}")
    if word0 != tile_words:
        raise GrammarError(f"runs: cover {word0} words per tile, tile_words is {tile_words}")


def validate_metal_planes(planes: MetalPlanes, bank: MetalTableBank) -> None:
    """Refuse, by field, anything a kernel could not read exactly as written."""
    fmt = served_metal_formats().get(planes.family)
    if fmt is None:
        raise GrammarError(f"family {planes.family!r} is in no served format of the contract")
    if planes.grid_name != fmt["grid"] or planes.window_bits != fmt["window_bits"]:
        raise GrammarError(
            f"{planes.family} is {fmt['grid']} at window_bits {fmt['window_bits']}; "
            f"these planes say {planes.grid_name} at {planes.window_bits}")
    rows, cols, arity = _int("rows", planes.rows, 1), _int("cols", planes.cols, 1), _int("arity", planes.arity)
    if arity != fmt["code_arity"] or rows % arity:
        raise GrammarError(
            f"arity {arity} does not match {planes.family}'s contract arity {fmt['code_arity']} "
            f"or does not divide {rows} rows")
    code_rows = rows // arity
    if _int("code_rows", planes.code_rows) != code_rows:
        raise GrammarError(f"code_rows {planes.code_rows}, expected rows // arity = {code_rows}")
    tile_words, n_tiles, rows_p = (_int(n, getattr(planes, n), 1) for n in ("tile_words", "n_tiles", "rows_p"))
    tail = TAIL_ROWS // arity
    if (rows_p % tail or not tiled_rows(code_rows, tail) <= rows_p <= tiled_rows(code_rows)
            or n_tiles != -(-rows_p // TILE_ROWS)):
        raise GrammarError(f"rows_p {rows_p}: {n_tiles} tiles of {TILE_ROWS}, the last whole or cut to whole "
                           f"{tail}-row items, must hold the {code_rows} codes")
    _int("row_offset", planes.row_offset, 0)
    _array("words", planes.words, np.int32, 1, (rows_p * tile_words // TILE_ROWS,))
    perm = _array("perm", planes.perm, np.int32, 1, (cols,))
    if not np.array_equal(np.sort(perm), np.arange(cols)):
        raise GrammarError(f"perm: not a permutation of 0..{cols - 1}")
    _check_runs(_array("runs", planes.runs, np.int32, 2), cols, tile_words,
                max_rate=fmt["max_rate"], run_tables=fmt["run_tables"], family=planes.family)
    state = _array("initial_state", planes.initial_state, np.int32, 1, (cols,))
    if state.size and not 0 <= int(state.min()) <= int(state.max()) < 1 << planes.window_bits:
        raise GrammarError(f"initial_state: outside 0..{(1 << planes.window_bits) - 1}")
    table = bank.get(planes.table_key)
    _array("table", table, _table_dtype(planes.grid_name), 1, (1 << planes.window_bits,))
    if planes.grid_name == "BF16":
        magnitude = table.view(np.uint16) & 0x7fff
        if np.any((magnitude != 0) & (magnitude < 0x80)):
            raise GrammarError("BF16 table contains an FP32 subnormal operand")
    _check_scales(planes, rows, cols, arity, plane=fmt["plane"])


def _check_scales(planes: MetalPlanes, rows: int, cols: int, arity: int, *, plane: str) -> None:
    lut = (planes.scale_plane, planes.scale_lut, planes.global_scale, planes.half)
    if planes.row_scale is not None:
        if plane != "channel":
            raise GrammarError(f"{planes.family} uses scale plane {plane!r}, not CHANNEL row_scale")
        if any(v is not None for v in lut):
            raise GrammarError("a CHANNEL unit (row_scale) carries no LUT scale fields")
        row_scale = _array("row_scale", planes.row_scale, np.float32, 1, (rows,))
        if not np.isfinite(row_scale).all():
            raise GrammarError("row_scale: non-finite")
        return
    if plane == "channel":
        raise GrammarError(f"{planes.family} uses scale plane 'channel' and requires row_scale")
    if any(v is None for v in lut):
        raise GrammarError("a unit with no row_scale carries the LUT scale fields: scale_plane, scale_lut, global_scale, half")
    half = _int("half", planes.half, 1)
    if cols % half or rows % 2 or arity != 2:
        raise GrammarError(f"LUT scales need cols % half == 0 and an even row count at arity 2: cols={cols} half={half} rows={rows} arity={arity}")
    _array("scale_plane", planes.scale_plane, np.uint8, 1, (cols // half * (rows // 2),))
    top = int(_array("scale_lut", planes.scale_lut, np.uint8, 1, (16,)).max())
    if top > POSITIVE_FINITE_E4M3FN[-1]:    # a kernel reads the byte as signed E4M3: 0x7F and 0xFF are NaN, the rest negative
        raise GrammarError(f"scale_lut: byte {top:#04x} is above {POSITIVE_FINITE_E4M3FN[-1]:#04x}, the last finite UE4M3 byte")
    with np.errstate(over="ignore", under="ignore"):
        scale = np.float32(planes.global_scale) if isinstance(planes.global_scale, float) else 0.
    if not np.isfinite(scale) or scale < np.finfo(np.float32).tiny:
        raise GrammarError("global_scale: expected a positive normal FP32 float")


def _check_routed_projection(name: str, proj: MetalRoutedProjection) -> None:
    experts, offsets = proj.experts, proj.word_offsets
    if not experts:
        raise GrammarError(f"{name}: no experts")
    _array(f"{name}.words", proj.words, np.int32, 1)
    _array(f"{name}.word_offsets", offsets, np.int64, 1, (len(experts) + 1,))
    if int(offsets[0]) != 0 or int(offsets[-1]) != proj.words.size or (np.diff(offsets) <= 0).any():
        raise GrammarError(f"{name}.word_offsets: must rise strictly from 0 to {proj.words.size}")
    if (offsets % _WORD_ALIGN).any():
        raise GrammarError(f"{name}.word_offsets: every expert must start on a 16-byte boundary (a multiple of {_WORD_ALIGN} words)")
    for e, planes in enumerate(experts):
        start, stop = int(offsets[e]), int(offsets[e + 1])
        pad = stop - start - planes.words.size
        if not 0 <= pad < _WORD_ALIGN or planes.words.ctypes.data != proj.words.ctypes.data + 4 * start:
            raise GrammarError(f"{name}.experts[{e}].words: not the view of words[{start}:] its offsets describe (pad {pad})")
        if proj.words[stop - pad:stop].any():
            raise GrammarError(f"{name}.experts[{e}]: padding words are not zero")


def validate_metal_routed_stack(stack: MetalRoutedStack, bank: MetalTableBank) -> None:
    """Refuse a stack whose experts, offsets or table plan do not agree, by name."""
    if len(stack.projections) != len(ROUTED_PROJECTIONS):
        raise GrammarError(f"a routed stack holds {ROUTED_PROJECTIONS}, got {len(stack.projections)} projections")
    n_experts = len(stack.projections[0].experts)
    for name, proj in zip(ROUTED_PROJECTIONS, stack.projections):
        _check_routed_projection(name, proj)
        if len(proj.experts) != n_experts:
            raise GrammarError(f"{name}: {len(proj.experts)} experts, gate_proj has {n_experts}")
        first = proj.experts[0]
        for e, planes in enumerate(proj.experts):
            validate_metal_planes(planes, bank)
            if int(planes.runs[-1, 0]) > WINDOW_GEMM_RATE_MAX:
                raise GrammarError(
                    f"{name}.experts[{e}]: rate {int(planes.runs[-1, 0])} exceeds routed "
                    f"WINDOW_GEMM_RATE_MAX {WINDOW_GEMM_RATE_MAX}")
            if (planes.rows, planes.cols, planes.family, planes.rows_p) != (first.rows, first.cols, first.family, first.rows_p):
                raise GrammarError(f"{name}.experts[{e}]: rows/cols/family/rows_p differ from expert 0")
    gate, up, down = (p.experts[0] for p in stack.projections)
    if len({gate.family, up.family, down.family}) != 1:
        raise GrammarError(f"gate {gate.family}, up {up.family}, down {down.family}: a routed stack's "
                           "projections share one family (routed_fused.fused_routed_window_supported)")
    if (gate.rows, gate.cols) != (up.rows, up.cols) or (down.cols, down.rows) != (gate.rows, gate.cols):
        raise GrammarError(
            f"gate {gate.rows}x{gate.cols}, up {up.rows}x{up.cols}, down {down.rows}x{down.cols}: "
            "gate and up are [intermediate, hidden] and down is [hidden, intermediate]")
    if gate.rows_p != up.rows_p:
        raise GrammarError(f"gate rows_p {gate.rows_p}, up rows_p {up.rows_p}: one gate/up launch reads one extent")
    keys = [[planes.table_key for planes in proj.experts] for proj in stack.projections]
    if len(stack.table_plan) != len(keys) or len(stack.table_keys) != len(keys):
        raise GrammarError(f"table_plan and table_keys each hold one entry per projection ({len(keys)})")
    for p, (name, (rows, owner)) in enumerate(zip(ROUTED_PROJECTIONS, stack.table_plan)):
        if not 0 <= owner <= p:
            raise GrammarError(f"{name}: table_plan owner {owner} is outside 0..{p}")
        held = tuple(stack.table_keys[p])
        if rows == 1 and len(set(keys[p])) != 1:
            raise GrammarError(f"{name}: holds one table but its experts read {len(set(keys[p]))} distinct tables")
        if held != (tuple(keys[p][:1]) if rows == 1 else tuple(keys[p])):
            raise GrammarError(f"{name}: table_keys do not match what its experts read")
        if owner < p and held != tuple(stack.table_keys[owner]):
            raise GrammarError(f"{name}: reads {ROUTED_PROJECTIONS[owner]}'s tables but holds different keys")
    if stack.table_plan != routed_table_plan(keys):
        raise GrammarError(f"table_plan {stack.table_plan} is not the plan of the experts' keys {routed_table_plan(keys)}")


# ---------------------------------------------------------------------------
# bytes
# ---------------------------------------------------------------------------


def _storage(obj, out: "list[np.ndarray]") -> None:
    if isinstance(obj, np.ndarray):
        out.append(obj)
    elif dataclasses.is_dataclass(obj):
        for field in dataclasses.fields(obj):
            _storage(getattr(obj, field.name), out)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _storage(item, out)
    elif isinstance(obj, MetalTableBank):
        out.extend(obj._rows.values())


def metal_resident_bytes(obj, bank: "MetalTableBank | None" = None) -> int:
    """Bytes of distinct array storage under ``obj`` (and ``bank``): shared bytes count once.

    A view inside another array, a bank row two units read and a tied vocabulary's one
    allocation are each counted once.  Unpriced: the exporter's price is
    ``resident_pricing``'s, and this is what the arrays hold.
    """
    arrays: "list[np.ndarray]" = []
    _storage(obj, arrays)
    if bank is not None:
        _storage(bank, arrays)
    spans = sorted((a.ctypes.data, a.ctypes.data + a.nbytes) for a in arrays if a.nbytes)
    total = end = 0
    for lo, hi in spans:
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


# ---------------------------------------------------------------------------
# preparation
# ---------------------------------------------------------------------------


def _rate_max(fmt: dict, rate_max, name: str) -> int:
    if rate_max is None:
        return fmt["max_rate"]
    if rate_max > fmt["max_rate"]:
        raise GrammarError(f"{name}: rate_max {rate_max} is above the contract's {fmt['max_rate']} for {fmt['family']}")
    return rate_max


def _planes_of(wire, bank: MetalTableBank, rows, cols, rate_max, name: str) -> MetalPlanes:
    metadata = wire.metadata
    fmt = _format_of(metadata, name)
    rate_max = _rate_max(fmt, rate_max, name)
    common = dict(family=fmt["family"], grid_name=fmt["grid"], window_bits=fmt["window_bits"],
                  table_key=bank.intern(metadata))
    if metadata.manifest.scale_plane.kind is ScalePlaneKind.CHANNEL:
        unit = prepare_window_compact(wire, rows=rows, cols=cols, device="cpu", rate_max=rate_max)
        rep, scales = unit.rep, dict(row_scale=_frozen(unit.scale.numpy()))
        n_rows, arity = rep.rows, 1
    else:
        unit = prepare_window_lut_compact(wire, rows=rows, cols=cols, device="cpu",
                                          tail=TAIL_ROWS // int(metadata.grid.arity))
        rep = unit.rep
        if int(rep.runs[-1, 0]) > rate_max:
            raise GrammarError(f"{name}: a column carries rate {int(rep.runs[-1, 0])}, above rate_max {rate_max}")
        scales = dict(scale_plane=_frozen(unit.scale_plane.numpy()), scale_lut=_frozen(unit.scale_lut.numpy()),
                      global_scale=float(unit.global_scale), half=int(unit.half))
        n_rows, arity = unit.rows, unit.arity
    planes = MetalPlanes(
        arity=arity, rows=n_rows, cols=rep.cols, code_rows=rep.rows, tile_words=rep.tile_words,
        n_tiles=rep.n_tiles, rows_p=rep.rows_p, words=_frozen(rep.words.numpy()),
        perm=_frozen(rep.perm.numpy()), runs=_frozen(rep.runs.numpy()),
        initial_state=_frozen(unit.initial_state.numpy()), row_offset=int(unit.row_offset),
        **common, **scales)
    validate_metal_planes(planes, bank)
    return planes


def prepare_metal_unit(blob: bytes, bank: MetalTableBank, *, rows=None, cols=None, rate_max=None,
                       name: str = "unit") -> MetalPlanes:
    wire = parse_compact_wire(blob, device="cpu", name=name)
    return _planes_of(wire, bank, rows, cols, rate_max, name)


def prepare_metal_fused(blob: bytes, bank: MetalTableBank, *, rate_max=None,
                        name: str = "fused") -> MetalFusedUnit:
    wires = parse_compact_expert(blob, device="cpu")
    roles = []
    for wire in wires:
        planes = _planes_of(wire, bank, None, None, rate_max, f"{name}.{wire.name}")
        if wire.rows != planes.rows:
            raise GrammarError(
                f"{name}.{wire.name}: fused member rows {wire.rows} disagrees with unit rows {planes.rows}")
        roles.append((wire.name, planes))
    return MetalFusedUnit(tuple(roles))


def prepare_metal_tied_vocab(blob: bytes, bank: MetalTableBank, *, rate_max=None,
                             name: str = "embed_tokens") -> MetalTiedVocab:
    return MetalTiedVocab(prepare_metal_unit(blob, bank, rate_max=rate_max, name=name))


def _projection(name: str, experts: "Sequence[MetalPlanes]") -> MetalRoutedProjection:
    """The experts' words in one allocation, each expert on a 16-byte boundary."""
    sizes = [planes.words.size for planes in experts]
    offsets = np.zeros(len(experts) + 1, np.int64)
    offsets[1:] = np.cumsum([-(-n // _WORD_ALIGN) * _WORD_ALIGN for n in sizes])
    words = _empty_aligned(int(offsets[-1]), np.int32)
    words[...] = 0
    for e, planes in enumerate(experts):
        words[offsets[e]:offsets[e] + sizes[e]] = planes.words
    words.flags.writeable = False
    offsets.flags.writeable = False
    views = tuple(dataclasses.replace(planes, words=words[offsets[e]:offsets[e] + sizes[e]])
                  for e, planes in enumerate(experts))
    return MetalRoutedProjection(views, words, _frozen(offsets))


def prepare_metal_routed(expert_blobs: "Sequence[Mapping[str, bytes]]", bank: MetalTableBank, *,
                         rate_max: int | None = None, name: str = "routed") -> MetalRoutedStack:
    """One routed layer from each expert's ``{w1|gate_proj: blob, w3|up_proj: blob, w2|down_proj: blob}``."""
    rate_max = WINDOW_GEMM_RATE_MAX if rate_max is None else rate_max
    if not expert_blobs:
        raise GrammarError(f"{name}: a routed stack holds at least one expert")
    if rate_max > WINDOW_GEMM_RATE_MAX:
        raise GrammarError(
            f"{name}: routed rate_max {rate_max} exceeds WINDOW_GEMM_RATE_MAX {WINDOW_GEMM_RATE_MAX}")
    canonical = {**MOE_SHARD_PROJECTIONS, **{p: p for p in ROUTED_PROJECTIONS}}
    per_projection: "list[list[MetalPlanes]]" = [[] for _ in ROUTED_PROJECTIONS]
    for e, blobs in enumerate(expert_blobs):
        named = {canonical.get(key): blob for key, blob in blobs.items()}
        if None in named or len(named) != len(blobs) or set(named) != set(ROUTED_PROJECTIONS):
            raise GrammarError(f"{name}.experts[{e}]: expected exactly {ROUTED_PROJECTIONS} (or {tuple(MOE_SHARD_PROJECTIONS)}), got {sorted(blobs)}")
        for p, proj in enumerate(ROUTED_PROJECTIONS):
            per_projection[p].append(prepare_metal_unit(named[proj], bank, rate_max=rate_max, name=f"{name}.experts[{e}].{proj}"))
    keys = [[planes.table_key for planes in experts] for experts in per_projection]
    plan = routed_table_plan(keys)
    held = []
    for p, (rows, owner) in enumerate(plan):
        held.append(held[owner] if owner < p else tuple(keys[p][:1]) if rows == 1 else tuple(keys[p]))
    stack = MetalRoutedStack(tuple(_projection(proj, experts) for proj, experts in zip(ROUTED_PROJECTIONS, per_projection)),
                             plan, tuple(held))
    validate_metal_routed_stack(stack, bank)
    return stack
