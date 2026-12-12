"""Python binding for the register-direct routed WINDOW kernel.

The kernel (``serving/csrc/regdirect_routed.cu``) decodes each warp's own MMA
A fragment from the FRAGMENT-ORDER wire (``tessera.fragment_wire``) and never
stages a decoded weight in shared memory.  This module owns its launch
geometry and its scratch; the routing front end (the per-expert class build)
owns the sorted routes and prefixes.

The resident SM121 FP8 T2 serving route selects this kernel.
"""
from __future__ import annotations

from collections.abc import Callable
import dataclasses
import functools
import os

import torch

from .errors import GrammarError
from .serving.backend import device_cache, load_for_device
from .fragment_geometry import (
    KS_MAX, KSTEP, TILE_ROWS as TILE, ZERO_PAGE_BYTES,
    require_dimensions, require_rate_profile, slot_words,
)
from .fragment_rates import FRAGMENT_RATES, history_lanes

SPLIT_GATE_UP_TILE = 64  # rows per task for split gate/up (mode 0, rt=16)
SUPERBLOCK_DECODE = 8    # physical columns per MMA tile and single-term decode routes
WARPS = 8             # regdirect_routed.cu: WARPS
THREADS = WARPS * 32  # regdirect_routed.cu: THREADS = WARPS * 32
PREFILL_XKC = 4       # regdirect_routed.cu: XKC (staged activation chunk and kseg_xs depth D)
WORD_BYTES = 4        # uint32_t wire word size in bytes
WIRE_WORDS_PER_LANE = 2  # own word + boundary word per lane per kseg_xs load
PREFILL_COST_RATE = 4  # assumed uniform R4 (R1024) rate for T2 prefill RT8/RT16 byte comparison
SUPPORTED_RATES = FRAGMENT_RATES      # T-8 R512 .. R1280 (R2 .. R5)
MODES = {"gate_up": 0, "down": 2}
GROUPS = {0: 1, 2: 2}                 # activation column groups per unit k-step
TABLES = {0: 2, 2: 1}                 # tables (and scale rows) per expert


def pack_rate(ra: int, rb: int, ksa: int) -> int:
    """One expert's rate profile as the kernel reads it: slots [0, ksa) at ``ra``, then ``rb``."""
    if isinstance(ra, bool) or isinstance(rb, bool) or isinstance(ksa, bool):
        raise GrammarError(f"rate profile requires integer (ra, rb, ksa), got ({ra!r}, {rb!r}, {ksa!r})")
    if ra not in SUPPORTED_RATES or rb not in SUPPORTED_RATES:
        raise GrammarError(f"register-direct serves rates {SUPPORTED_RATES}, got ({ra}, {rb})")
    if not 0 <= ksa <= KS_MAX:
        raise GrammarError(f"ksa {ksa} outside [0, {KS_MAX}]")
    return int(ra) | (int(rb) << 4) | (int(ksa) << 8)


def _validate_packed_rate(
    packed: int,
    ks: int,
    *,
    expert: int | None = None,
    supported_rates: tuple[int, ...] = SUPPORTED_RATES,
    error_cls: type[Exception] = GrammarError,
) -> tuple[int, int, int]:
    ra, rb, ksa = packed & 15, (packed >> 4) & 15, packed >> 8
    prefix = f"expert {expert}: " if expert is not None else ""
    if ra not in supported_rates or rb not in supported_rates:
        raise error_cls(f"{prefix}register-direct serves rates {supported_rates}, got ({ra}, {rb})")
    if not 0 <= ksa <= ks:
        raise error_cls(f"{prefix}ksa {ksa} outside [0, {ks}]")
    return ra, rb, ksa


def _require_plane(
    name: str,
    tensor: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    *,
    length: int | None = None,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise GrammarError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise GrammarError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype != dtype or tensor.layout != torch.strided:
        dtype_name = str(dtype).removeprefix("torch.")
        raise GrammarError(f"{name} requires strided {dtype_name}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise GrammarError(f"{name} must be contiguous")
    if tensor.ndim != 1 or (length is not None and tensor.shape[0] != length):
        dtype_name = str(dtype).removeprefix("torch.")
        want = f"[{length}]" if length is not None else "1D"
        raise GrammarError(f"{name} requires {dtype_name} {want}, got {tensor.dtype} {tuple(tensor.shape)}")


def validate_kperm(
    kperm: torch.Tensor,
    *,
    experts: int,
    groups: int,
    device: torch.device | None = None,
    error_cls: type[Exception] = GrammarError,
) -> None:
    """Check the column-group permutation for each expert on the host."""
    if not isinstance(kperm, torch.Tensor):
        raise error_cls(f"kperm must be a torch.Tensor, got {type(kperm).__name__}")
    if device is not None and kperm.device != device:
        raise error_cls(f"kperm must be on {device}, got {kperm.device}")
    if kperm.dtype != torch.int16 or kperm.layout != torch.strided:
        raise error_cls(f"kperm must be strided int16, got {kperm.layout} {kperm.dtype}")
    if not kperm.is_contiguous():
        raise error_cls("kperm must be contiguous")
    if kperm.shape != (experts, groups):
        raise error_cls(f"kperm must have shape {(experts, groups)}, got {tuple(kperm.shape)}")
    expected = torch.arange(groups, dtype=torch.int16, device="cpu").expand(experts, -1)
    if not torch.equal(kperm.cpu().sort().values, expected):
        raise error_cls("kperm must contain every column group once per expert")


def validate_rate_offsets(
    rate: torch.Tensor,
    expert_word0: torch.Tensor,
    expert_hist0: torch.Tensor,
    *,
    rows: int,
    ks: int,
    supported_rates: tuple[int, ...] = SUPPORTED_RATES,
    error_cls: type[Exception] = GrammarError,
) -> tuple[int, int]:
    """Validate packed expert rates and exact prefix-sum wire/history offsets.

    Callers must have already checked 1D ``[E]`` shapes and dtypes of ``rate``,
    ``expert_word0``, and ``expert_hist0``. Returns ``(need_wire, need_hist)``.
    """
    need_wire = need_hist = 0
    for e, (packed, w0, h0) in enumerate(zip(rate.tolist(), expert_word0.tolist(), expert_hist0.tolist())):
        ra, rb, ksa = _validate_packed_rate(
            packed, ks, expert=e, supported_rates=supported_rates, error_cls=error_cls
        )
        if w0 != need_wire:
            raise error_cls(f"expert {e}: expert_word0 is {w0}, rate profile requires prefix offset {need_wire}")
        if h0 != need_hist:
            raise error_cls(f"expert {e}: expert_hist0 is {h0}, rate profile requires prefix offset {need_hist}")
        for count, value in ((ksa, ra), (ks - ksa, rb)):
            words, history = slot_words(rows, value)
            need_wire += count * words
            need_hist += count * history
    return need_wire, need_hist


@dataclasses.dataclass(frozen=True)
class Geometry:
    """The launch geometry the kernel owns (the front-end contract's kernel side)."""
    route_tiles: int         # 1: the decode path; 8 or 16: prefill (gate/up at 16 splits by projection)
    superblock: int          # logical routes per superblock item
    k_parts: int             # P
    tiles: int               # task tiles per item
    grid: int
    projections: int = TABLES[0]  # Old five-field geometries reserve space for gate and up.

    @property
    def prefill(self) -> bool:
        return self.route_tiles > 1

    @property
    def units_per_item(self) -> int:
        """Work units per superblock item: the factor of the front end's interval rule."""
        return self.tiles * self.k_parts


def _ceildiv(a: int, b: int) -> int:
    return -(-a // b)


def _columns(two_term_act: bool) -> int:
    return SUPERBLOCK_DECODE // 2 if two_term_act else SUPERBLOCK_DECODE


def _task_rows(mode: int, rt: int) -> int:
    return SPLIT_GATE_UP_TILE if (mode == 0 and rt == 16) else TILE


def _balanced_items(routes: int, experts: int, superblock: int) -> int:
    """Superblock items when ``routes`` are distributed evenly across ``experts``."""
    q, rem = divmod(routes, experts)
    return rem * _ceildiv(q + 1, superblock) + (experts - rem) * _ceildiv(q, superblock)


def _require_occupancy(blocks: int) -> int:
    if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks < 1:
        raise GrammarError(f"blocks_per_sm must be an integer >= 1, got {blocks!r}")
    return blocks


def _width_for_routes(routes: int, experts: int, cols: int) -> int:
    capacity = cols * experts
    if routes <= capacity:
        return 1
    return 8 if routes <= 8 * capacity else 16


def route_tiles(m: int, top_k: int, experts: int) -> int:
    """Select 1, 8 or 16 tiles from the mean routes per expert for single-term activations.
    At M=4096 in stage-1 gpu-01, two 64-route superblocks doubled the time; a 128-route
    single-term superblock let the kernel read each expert's wire once.

    Two-term activations depend on projection geometry and device occupancy; call
    :func:`geometry` with ``two_term_act=True``.
    """
    return _width_for_routes(m * top_k, experts, _columns(False))


DECODE_DEPTH = 4       # the decode path's prefetch depth (rd_decode D): the pipeline refill, in k-steps


def k_parts(items: int, tiles: int, grid: int, ks: int) -> int:
    """Choose the K part count for decode (rt=1). Minimize CTA rounds times
    the sum of K steps per part and pipeline refill depth."""
    best, best_cost = 1, None
    for p in range(1, min(8, ks) + 1):
        rounds = _ceildiv(items * tiles * p, grid)
        cost = rounds * (ks / p + DECODE_DEPTH)
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = p, cost
    return best


@functools.lru_cache
def _dense_t2_geometry(mode: int, items: int, tiles: int, ks: int, grid1: int, grid8: int) -> Geometry:
    """Select RT1 only when every legal rate profile costs fewer source bytes than RT8."""
    cols = _columns(True)
    parts = k_parts(items, tiles, grid1, ks)
    rounds1 = _ceildiv(items * tiles * parts, grid1)
    rounds8 = _ceildiv(tiles, grid8)  # All routes fit in one RT8 item.
    groups = GROUPS[mode]
    projections = TABLES[mode]
    # Write and read four FP32 accumulators per thread and projection.
    partials = 2 * projections * 4 * THREADS * WORD_BYTES if parts > 1 else 0
    stage = _ceildiv(ks, PREFILL_XKC) * PREFILL_XKC * SUPERBLOCK_DECODE * 8 * groups * KSTEP
    prefill = Geometry(8, 8 * cols, 1, tiles, grid8, projections)

    def loads(steps: int, depth: int) -> int:
        return (1 + _ceildiv(steps, depth)) * depth * THREADS if steps else 0

    single = tuple((rate, rate) for rate in SUPPORTED_RATES)
    mixed = tuple((a, b) for a in SUPPORTED_RATES for b in SUPPORTED_RATES if a != b)
    wire = WIRE_WORDS_PER_LANE * WORD_BYTES
    for split in range(1, ks + 1):
        profiles = single if split == ks else mixed
        a8, b8 = loads(split, PREFILL_XKC), loads(ks - split, PREFILL_XKC)
        for part in range(parts):
            lo, hi = part * ks // parts, (part + 1) * ks // parts
            first = max(0, min(split, hi) - lo)
            a1, b1 = loads(first, DECODE_DEPTH), loads(hi - lo - first, DECODE_DEPTH)
            # For each part, RT1 minus RT8 is affine in the two wire rates.
            delta_a = (rounds1 * a1 - rounds8 * a8) * wire
            delta_b = (rounds1 * b1 - rounds8 * b8) * wire
            fixed = rounds1 * ((a1 + b1) * 2 * WORD_BYTES * groups + partials) - rounds8 * stage
            if any(delta_a * ra + delta_b * rb + fixed >= 0 for ra, rb in profiles):
                return prefill
    return Geometry(1, cols, parts, tiles, grid1, projections)


def _t2_prefill_route_tiles(
    mode: int,
    routes: int,
    rows: int,
    experts: int,
    ks: int,
    sms: int,
    blocks8: int,
    blocks16: int,
) -> int:
    """Choose T2 prefill width (8 or 16) when ``routes > 32 * experts``.

    Compare rounds times source load bytes per task in ``rd_prefill``.
    Count wire and boundary loads at assumed uniform rate ``PREFILL_COST_RATE`` (R4).
    Split gate/up (``mode == 0, rt == 16``) halves warp wire words.
    Add CTA activation-staging bytes over ``PREFILL_XKC``-rounded k-steps.
    Ties keep 8. Rate sensitivity lives in
    ``docs/measurements/2026-12-03-regdirect-routed-t2-prefill-dispatch-gb10.md``.
    """
    cols = _columns(True)
    groups = GROUPS[mode]
    loads = (1 + _ceildiv(ks, PREFILL_XKC)) * PREFILL_XKC
    stage_steps = _ceildiv(ks, PREFILL_XKC) * PREFILL_XKC
    scores: dict[int, int] = {}
    for rt, blocks in ((8, blocks8), (16, blocks16)):
        items = _balanced_items(routes, experts, cols * rt)
        tiles = rows // _task_rows(mode, rt)
        rounds = _ceildiv(items * tiles, sms * blocks)
        words = _ceildiv(PREFILL_COST_RATE, 2) if (rt == 16 and mode == 0) else PREFILL_COST_RATE
        wire = loads * THREADS * WIRE_WORDS_PER_LANE * words * WORD_BYTES
        stage = stage_steps * (SUPERBLOCK_DECODE * rt) * groups * KSTEP
        scores[rt] = rounds * (wire + stage)
    return 8 if scores[8] <= scores[16] else 16


def geometry(mode: int, m: int, top_k: int, rows: int, experts: int, ks: int, sms: int, *,
             two_term_act: bool = False, blocks_per_sm: Callable[[int], int] | None = None) -> Geometry:
    occupancy = blocks_per_sm if blocks_per_sm is not None else (
        lambda width: _ext().blocks_per_sm(mode, width, False, two_term_act)
    )
    cols = _columns(two_term_act)
    routes = m * top_k
    rt = _width_for_routes(routes, experts, cols)
    if two_term_act and experts == 1 and rt == 8:
        return _dense_t2_geometry(mode, _ceildiv(routes, cols), rows // TILE, ks,
                                  sms * _require_occupancy(occupancy(1)), sms * _require_occupancy(occupancy(8)))
    if two_term_act and rt == 16:
        b8 = _require_occupancy(occupancy(8))
        b16 = _require_occupancy(occupancy(16))
        rt = _t2_prefill_route_tiles(mode, routes, rows, experts, ks, sms, b8, b16)
        blocks = b8 if rt == 8 else b16
    else:
        blocks = _require_occupancy(occupancy(rt))
    tiles = rows // _task_rows(mode, rt)
    grid = sms * blocks
    items = min(experts, routes)                 # the balanced estimate; the device sees the real count
    parts = 1 if rt > 1 else k_parts(items, tiles, grid, ks)
    return Geometry(rt, cols * rt, parts, tiles, grid, TABLES[mode])


def scratch(geom: Geometry, experts: int, routes: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate private scratch on the launch stream. Work units use absolute item indices."""
    live = min(experts, routes)
    units = (live + (routes - live) // geom.superblock) * geom.tiles if geom.route_tiles == 1 and geom.k_parts > 1 else 0
    stride = geom.projections * TILE * SUPERBLOCK_DECODE
    return (torch.empty(units * geom.k_parts * stride, dtype=torch.float32, device=device),
            torch.zeros(units, dtype=torch.int32, device=device))


def with_zero_row(x: torch.Tensor) -> torch.Tensor:
    """The activation buffer the kernel reads: ``x`` with one zero row appended (row M)."""
    out = x.new_empty((x.shape[0] + 1, x.shape[1]))
    out[:-1].copy_(x)
    out[-1].zero_()
    return out


@device_cache
def _ext(*, device=None):
    """Build and load the kernel on this process's platform."""
    from torch.utils.cpp_extension import load

    from tessera.serving.backend import (
        backend as detect_backend,
        ensure_toolchain_on_path,
        pin_build_arch,
        device_probes, PlatformMismatchError, platform_of_this_process,
        offload_flags,
        retained_flags_match,
    )
    from .serving.ext import guarded_build_name, jit_build_directory, native_source_path
    from .load_built import load_built
    platform_token, probed_platform_token = device_probes(device)
    if (retained := load_built("tessera_regdirect_routed", torch=torch, platform_token=platform_token,
                               probed_platform_token=probed_platform_token,
                               retained_flags_match=retained_flags_match)) is not None:
        return retained

    ensure_toolchain_on_path(torch)
    if detect_backend(torch) != "cuda":
        raise RuntimeError("the register-direct routed kernel is CUDA (mma.sync, cp.async)")
    src = native_source_path("tessera_regdirect_routed")
    token = platform_token(torch=torch)
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.expanduser("~/tmp/torch-ext-routed-fused")
    build = os.path.join(root, guarded_build_name(f"tessera_regdirect_routed_{token}"))
    pin_build_arch(token, torch)
    flags = ["-O3", "-lineinfo", *offload_flags(token)]
    with jit_build_directory(build) as build:
        lib = load(name="tessera_regdirect_routed", sources=[src], build_directory=build,
                    extra_cuda_cflags=flags, verbose=bool(os.environ.get("TESSERA_ROUTED_FUSED_VERBOSE")))
    probed = platform_of_this_process(torch, device)
    if token != probed:
        raise PlatformMismatchError(f"register-direct routed library targets {token}, device reports {probed}")
    return lib


@dataclasses.dataclass
class FragmentStack:
    """One projection mode's fragment-order planes for every expert of a layer (storage order)."""
    mode: int                    # 0 gate/up, 2 down
    wire: torch.Tensor           # int32 [words]
    expert_word0: torch.Tensor   # int64 [E]
    hist: torch.Tensor           # int32 [words]
    expert_hist0: torch.Tensor   # int64 [E]
    rate: torch.Tensor           # int32 [E], pack_rate
    kperm: torch.Tensor          # int16 [E, KS * groups]
    table: torch.Tensor          # uint8 [E, tables, 16384]
    wscale: torch.Tensor         # float32 [E, tables, rows]
    ks: int                      # unit k-steps

    def __post_init__(self):
        if self.mode not in GROUPS:
            raise ValueError(f"mode is 0 (gate/up) or 2 (down), got {self.mode}")
        if not 1 <= self.ks <= KS_MAX:
            raise GrammarError(f"ks {self.ks} outside [1, {KS_MAX}]")
        validate_planes(self.mode, (
            self.wire, self.expert_word0, self.hist, self.expert_hist0,
            self.rate, self.kperm, self.table, self.wscale,
        ), ks=self.ks)
        self.zeros = torch.zeros(ZERO_PAGE_BYTES, dtype=torch.uint8, device=self.wire.device)

    @property
    def experts(self) -> int:
        return self.table.shape[0]

    @property
    def rows(self) -> int:
        return self.wscale.shape[2]

    @property
    def k(self) -> int:
        return self.ks * GROUPS[self.mode] * KSTEP

    def planes(self) -> tuple:
        """The weight planes in :data:`PAYLOAD_FIELDS` order (without the scratch)."""
        return tuple(getattr(self, name) for name in PAYLOAD_FIELDS)

    def launch(self, geom: Geometry, x_zero_row: torch.Tensor, a_scale: torch.Tensor, offsets: torch.Tensor,
               sorted_routes: torch.Tensor, route_weight: torch.Tensor | None, item_off: torch.Tensor,
               e0: int, e1: int, out: torch.Tensor, part: torch.Tensor, arrive: torch.Tensor, *, top_k: int,
               a_row_mode: int, mul_weight: bool, limit: float, l2_hint: bool | None = None,
               dump: torch.Tensor | None = None, x_lo: torch.Tensor | None = None,
               a_scale_lo: torch.Tensor | None = None) -> None:
        """One launch over experts [e0, e1) on the current stream.  ``item_off`` must count
        superblocks of ``geom.superblock`` routes. Keep the scratch private until this launch completes."""
        forward(self.mode, self.planes() + (part, arrive), geom, x_zero_row, a_scale, offsets, sorted_routes,
                route_weight, item_off, e0, e1, out, top_k=top_k, a_row_mode=a_row_mode, mul_weight=mul_weight,
                limit=limit, l2_hint=l2_hint, dump=dump, x_lo=x_lo, a_scale_lo=a_scale_lo)


#: Read-only layer planes in native argument order.
PAYLOAD_FIELDS = ("wire", "expert_word0", "hist", "expert_hist0", "rate", "kperm", "table", "wscale", "zeros")


def payload_rows_ks(mode: int, payload) -> tuple[int, int, int]:
    """(experts, rows, unit k-steps) of a payload, read off its own planes."""
    kperm, wscale = payload[PAYLOAD_FIELDS.index("kperm")], payload[PAYLOAD_FIELDS.index("wscale")]
    return int(wscale.shape[0]), int(wscale.shape[2]), int(kperm.shape[1]) // GROUPS[mode]


def validate_planes(mode: int, payload, *, ks: int | None = None) -> tuple[int, int]:
    """Validate expert permutations, rates, prefix offsets, and plane sizes on the host."""
    if mode not in GROUPS:
        raise ValueError(f"mode is 0 (gate/up) or 2 (down), got {mode}")
    if len(payload) < len(PAYLOAD_FIELDS) - 1:
        raise GrammarError(f"payload requires at least {len(PAYLOAD_FIELDS) - 1} planes, got {len(payload)}")
    wire, w0, hist, h0, rate, kperm, table, wscale = payload[:8]
    if not isinstance(wire, torch.Tensor):
        raise GrammarError(f"wire must be a torch.Tensor, got {type(wire).__name__}")
    device = wire.device
    _require_plane("wire", wire, torch.int32, device)
    _require_plane("hist", hist, torch.int32, device)
    if not isinstance(table, torch.Tensor) or table.ndim != 3:
        raise GrammarError("table must be a 3D tensor [E, NTAB, 16384]")
    if not isinstance(wscale, torch.Tensor) or wscale.ndim != 3:
        raise GrammarError("wscale must be a 3D tensor [E, NTAB, rows]")
    groups_per_step = GROUPS[mode]
    if ks is None:
        if not isinstance(kperm, torch.Tensor) or kperm.ndim != 2 or kperm.shape[1] % groups_per_step:
            raise GrammarError("kperm must be a 2D tensor [E, ks * groups]")
        ks = kperm.shape[1] // groups_per_step
    experts, _, rows = wscale.shape
    if table.shape[0] != experts:
        raise GrammarError(f"expert count mismatch: table {table.shape[0]}, wscale {experts}")
    require_dimensions(rows, ks)
    _require_plane("rate", rate, torch.int32, device, length=experts)
    _require_plane("expert_word0", w0, torch.int64, device, length=experts)
    _require_plane("expert_hist0", h0, torch.int64, device, length=experts)
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise GrammarError("validate_planes cannot run during CUDA graph capture")
    validate_kperm(kperm, experts=experts, groups=ks * groups_per_step, device=device)
    need_wire, need_hist = validate_rate_offsets(rate, w0, h0, rows=rows, ks=ks)
    if wire.numel() < need_wire:
        raise GrammarError(f"wire has {wire.numel()} words, rate profile requires at least {need_wire}")
    if hist.numel() < need_hist:
        raise GrammarError(f"hist has {hist.numel()} words, rate profile requires at least {need_hist}")
    return need_wire, need_hist


def forward(mode: int, payload, geom: Geometry, x_zero_row: torch.Tensor, a_scale: torch.Tensor,
            offsets: torch.Tensor, sorted_routes: torch.Tensor, route_weight: torch.Tensor | None,
            item_off: torch.Tensor, e0: int, e1: int, out: torch.Tensor, *, top_k: int, a_row_mode: int,
            mul_weight: bool, limit: float, l2_hint: bool | None = None, dump: torch.Tensor | None = None,
            x_lo: torch.Tensor | None = None, a_scale_lo: torch.Tensor | None = None) -> None:
    """Launch with the layer planes followed by caller-owned part and arrive buffers."""
    if geom.prefill and geom.k_parts != 1:
        raise ValueError("prefill requires k_parts=1")
    wire, w0, hist, h0, rate, kperm, table, wscale, zeros, part, arrive = payload
    _, _, ks = payload_rows_ks(mode, payload)
    hint = geom.prefill if l2_hint is None else l2_hint      # activation reuse exists at prefill only
    rw = route_weight if route_weight is not None else torch.empty(0, dtype=torch.float32, device=out.device)
    dbuf = dump if dump is not None else torch.empty(1, dtype=torch.uint8, device=out.device)
    if (x_lo is None) != (a_scale_lo is None):
        raise ValueError("supply x_lo and a_scale_lo together")
    width = _columns(x_lo is not None) * geom.route_tiles
    if geom.superblock != width:
        terms = "single-term" if x_lo is None else "two-term"
        raise ValueError(f"{terms} launch requires superblock {width}, got {geom.superblock}")
    residual = () if x_lo is None else (x_lo, a_scale_lo)
    load_for_device(x_zero_row.device, _ext).forward(mode, geom.route_tiles, dump is not None, wire, w0, hist, h0, rate, kperm, table, wscale,
                   x_zero_row, a_scale, offsets, sorted_routes, rw, item_off, e0, e1, out, part, arrive, dbuf, zeros,
                   ks, top_k, geom.k_parts, a_row_mode, mul_weight, limit, hint, geom.grid, *residual)


# ---------------------------------------------------------------------------
# the layer build: fragment-order stacks from the class build's construction planes
# ---------------------------------------------------------------------------
def fragment_stack(mode: int, experts) -> dict:
    """The :class:`FragmentStack` planes of one projection mode.

    ``experts`` yields, per expert in storage order, ``(codes [P, rows, cols], rates,
    start [P, cols] | None, table uint8 [P, 2^14], scale fp32 [P, rows])``: P = 2 (gate, up) for
    mode 0, 1 (down) for mode 2, codes in original column order.  Each is repacked with
    :func:`tessera.fragment_layout.repack_codes` on the codes' device."""
    from .fragment_layout import repack_codes
    group = "gate_up" if mode == 0 else "down"
    wire, hist, w0, h0, rate, kperm, table, wscale = [], [], [], [], [], [], [], []
    wo = ho = 0
    for codes, rates, start, tab, scale in experts:
        fw = repack_codes(codes, tuple(rates), projection_group=group, start_state=start)
        h = int(fw.unit_offsets[0, 0, 0] - fw.expert_offsets[0])
        slot_rates = fw.rates.tolist()
        if len(slot_rates) > KS_MAX:
            raise GrammarError(f"register-direct supports at most {KS_MAX} unit k-steps, got {len(slot_rates)}")
        require_rate_profile(slot_rates)
        ra, rb = slot_rates[0], slot_rates[-1]
        rate.append(pack_rate(ra, rb, slot_rates.count(ra) if ra != rb else len(slot_rates)))
        wire.append(fw.words[h:]); hist.append(fw.words[:h])
        w0.append(wo); h0.append(ho)
        wo += wire[-1].numel(); ho += h
        kperm.append(fw.perm.to(codes.device)); table.append(tab); wscale.append(scale.float())
    device = wire[0].device
    return dict(mode=mode, wire=torch.cat(wire), expert_word0=torch.tensor(w0, dtype=torch.int64, device=device),
                hist=torch.cat(hist), expert_hist0=torch.tensor(h0, dtype=torch.int64, device=device),
                rate=torch.tensor(rate, dtype=torch.int32, device=device), kperm=torch.stack(kperm).contiguous(),
                table=torch.stack(table).contiguous(), wscale=torch.stack(wscale).contiguous(),
                ks=kperm[0].numel() // GROUPS[mode])


def _bundle_expert(bundle, e: int):
    """Expert ``e`` of a routed construction bundle (``window_gemm_grouped.PreparedGroupedWindowGemm``):
    BODY codes ``[rows, cols]``, per-column rates and the start state (or None), original column order."""
    from .kernel_window_gemv import Repacked, unpack_tile_words
    from . import window_geometry
    words = bundle.words_all
    total = int(bundle.total_words[e])
    words = words[e, :total] if words.dim() == 2 else words.narrow(0, int(bundle.word_off[e]), total)
    runs = bundle.runs_all[int(bundle.run_off[e]):int(bundle.run_off[e + 1])].reshape(-1, 4)
    perm = bundle.perm_all[e].long()
    n_tiles = _ceildiv(int(bundle.rows), window_geometry.TILE_ROWS)
    rep = Repacked(words=words, tile_words=int(bundle.tile_words[e]), n_tiles=n_tiles, rows=int(bundle.rows),
                   cols=int(bundle.cols), rows_p=n_tiles * window_geometry.TILE_ROWS, perm=perm, runs=runs, rates=(),
                   word_layout=str(bundle.word_layout))
    codes = unpack_tile_words(rep)
    permuted = torch.empty(int(bundle.cols), dtype=torch.int64)
    for r, col0, n, _ in runs.tolist():
        permuted[col0:col0 + n] = r
    rates = torch.empty_like(permuted)
    rates[perm.cpu()] = permuted
    start = None
    if int(bundle.has_init[e]):
        start = torch.empty(int(bundle.cols), dtype=torch.int64, device=codes.device)
        start[perm] = bundle.init_all[e].to(torch.int64)                       # init_perm[j] = init[perm[j]]
    return codes, tuple(rates.tolist()), start


def layer_stacks(gate, up, down, tables, rungs: "dict | None" = None) -> dict:
    """``{0: gate/up planes, 2: down planes}`` from the class build's full-layer bundles and their
    composed tables (``routed_fused.compose_table8``: uint8 ``[E, 2^14]``, the E4M3 instruction's).
    ``rungs[e]`` = (gate, up, down) q256: each expert's rates must spend exactly that rung."""
    for b, t in zip((gate, up, down), tables):
        if b.family != "e4m3" or int(b.window_bits) != 14:
            raise GrammarError(f"the register-direct kernel serves the e4m3 family at a 14-bit window with "
                               f"the row-scale epilogue, got {b.family}/L={b.window_bits}")
        if t.dtype != torch.uint8 or tuple(t.shape) != (int(b.experts), 1 << 14):
            raise GrammarError("the register-direct kernel reads compose_table8's uint8 [E, 2^14] byte table")
    n = int(down.experts)

    def spend(e, which, rates):
        if rungs is not None and sum(rates) * 256 != rungs[e][which] * len(rates):
            raise GrammarError(f"expert {e}: rates spend {sum(rates) * 256 / len(rates):g} q256, "
                               f"its class declares {rungs[e][which]}")

    def gate_up():
        for e in range(n):
            (cg, rg, sg), (cu, ru, su) = _bundle_expert(gate, e), _bundle_expert(up, e)
            if rg != ru:
                raise GrammarError(f"expert {e}: gate and up differ in rate; one k-step carries both")
            spend(e, 0, rg)
            spend(e, 1, ru)
            start = None if sg is None and su is None else torch.stack(
                [s if s is not None else torch.zeros_like(cg[0], dtype=torch.int64) for s in (sg, su)])
            yield (torch.stack([cg, cu]), rg, start, torch.stack([tables[0][e], tables[1][e]]),
                   torch.stack([gate.scale_all[e], up.scale_all[e]]))

    def down_():
        for e in range(n):
            c, r, s = _bundle_expert(down, e)
            spend(e, 2, r)
            yield c.unsqueeze(0), r, None if s is None else s.unsqueeze(0), tables[2][e].unsqueeze(0), down.scale_all[e].unsqueeze(0)

    return {0: fragment_stack(0, gate_up()), 2: fragment_stack(2, down_())}
