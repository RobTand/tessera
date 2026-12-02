"""The register-direct routed window kernel: the Python owner (eng-regdirect-build, stage 1).

The kernel (``serving/csrc/regdirect_routed.cu``) decodes each warp's own MMA
A fragment from the FRAGMENT-ORDER wire (``tessera.fragment_wire``) and never
stages a decoded weight in shared memory.  This module owns its launch
geometry and its scratch; the routing front end (the per-expert class build)
owns the sorted routes, prefixes and streams.

Stage 1 is not a serving path: today's fused routed kernel stays selected until
this one passes D41 rows, a G3 v2 check and an end-to-end serve (CEO, 2026-10-07).
"""
from __future__ import annotations

import dataclasses
import functools
import os

import torch

from .errors import GrammarError
from .fragment_wire import FRAGMENT_RATES, history_lanes

TILE = 128            # rows per task
KSTEP = 32            # columns per pair group per unit k-step
KS_MAX = 128          # unit k-steps per expert
SUPERBLOCK_DECODE = 8                 # routes per decode superblock (one route tile)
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
    n_tiles = (rows + TILE - 1) // TILE
    need_wire = need_hist = 0
    for e, (packed, w0, h0) in enumerate(zip(rate.tolist(), expert_word0.tolist(), expert_hist0.tolist())):
        ra, rb, ksa = _validate_packed_rate(
            packed, ks, expert=e, supported_rates=supported_rates, error_cls=error_cls
        )
        if w0 != need_wire:
            raise error_cls(f"expert {e}: expert_word0 is {w0}, rate profile requires prefix offset {need_wire}")
        if h0 != need_hist:
            raise error_cls(f"expert {e}: expert_hist0 is {h0}, rate profile requires prefix offset {need_hist}")
        need_wire += n_tiles * (ksa * ra + (ks - ksa) * rb) * 8 * 32
        need_hist += ksa * ra * history_lanes(ra) + (ks - ksa) * rb * history_lanes(rb)
    return need_wire, need_hist


@dataclasses.dataclass(frozen=True)
class Geometry:
    """The launch geometry the kernel owns (the front-end contract's kernel side)."""
    route_tiles: int         # 1: the decode path; 8 or 16: prefill (gate/up at 16 splits by projection)
    superblock: int          # routes per superblock item (8 x route tiles)
    k_parts: int             # P
    tiles: int               # task tiles per item
    grid: int

    @property
    def prefill(self) -> bool:
        return self.route_tiles > 1

    @property
    def units_per_item(self) -> int:
        """Work units per superblock item: the factor of the front end's interval rule."""
        return self.tiles * self.k_parts


def route_tiles(m: int, top_k: int, experts: int) -> int:
    """The decode path (1) until an expert averages more routes than one decode superblock
    holds (8); then 64-route superblocks (8); above 64 routes per expert, 128 (16), so each
    expert's wire is read once (stage-1 gpu-01: at M = 4096 two 64-route superblocks per
    expert doubled the time)."""
    routes = m * top_k
    if routes <= SUPERBLOCK_DECODE * experts:
        return 1
    return 8 if routes <= 64 * experts else 16


def is_prefill(m: int, top_k: int, experts: int) -> bool:
    return route_tiles(m, top_k, experts) > 1


DECODE_DEPTH = 4       # the decode path's prefetch depth (rd_decode D): the pipeline refill, in k-steps


def k_parts(items: int, tiles: int, grid: int, ks: int) -> int:
    """K parts for the decode path: the P in 1..8 with the least estimated time per CTA,
    rounds x (k-steps per part + the pipeline refill of DECODE_DEPTH k-steps).  A part costs a
    refill and a partial-sum exchange, so P > 1 pays only where it fills idle CTAs (gate/up at
    M = 1: P = 3; M = 16 and down at M = 1: P = 1)."""
    best, best_cost = 1, None
    for p in range(1, min(8, ks) + 1):
        rounds = -(-(items * tiles * p) // grid)
        cost = rounds * (ks / p + DECODE_DEPTH)
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = p, cost
    return best


def geometry(mode: int, m: int, top_k: int, rows: int, experts: int, ks: int, sms: int) -> Geometry:
    rt = route_tiles(m, top_k, experts)
    task_rows = 64 if (mode == 0 and rt == 16) else TILE      # the split gate/up variant
    tiles = rows // task_rows
    grid = sms * _ext().blocks_per_sm(mode, rt, False)
    items = min(experts, m * top_k)              # the balanced estimate; the device sees the real count
    parts = 1 if rt > 1 else k_parts(items, tiles, grid, ks)
    return Geometry(rt, 8 * rt, parts, tiles, grid)


def scratch(geom: Geometry, experts: int, routes: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate private scratch on the launch stream. Work units use absolute item indices."""
    live = min(experts, routes)
    units = (live + (routes - live) // geom.superblock) * geom.tiles if geom.k_parts > 1 else 0
    return (torch.empty(units * geom.k_parts * 2 * TILE * geom.superblock, dtype=torch.float32, device=device),
            torch.zeros(units, dtype=torch.int32, device=device))


def with_zero_row(x: torch.Tensor) -> torch.Tensor:
    """The activation buffer the kernel reads: ``x`` with one zero row appended (row M)."""
    out = x.new_empty((x.shape[0] + 1, x.shape[1]))
    out[:-1].copy_(x)
    out[-1].zero_()
    return out


@functools.lru_cache(maxsize=None)
def _ext():
    """Build and load the kernel on this process's platform.  Not a serving path (stage 1)."""
    from torch.utils.cpp_extension import load

    from tessera.serving.backend import (
        backend as detect_backend,
        ensure_toolchain_on_path,
        pin_build_arch,
        platform_token,
        probed_platform_token,
        offload_flags,
        retained_flags_match,
    )
    from .jit_build_lock import GUARDED_BUILD_SUFFIX, jit_build_lock
    from .load_built import load_built
    if (retained := load_built("tessera_regdirect_routed", torch=torch, platform_token=platform_token,
                               probed_platform_token=probed_platform_token,
                               retained_flags_match=retained_flags_match)) is not None:
        return retained

    ensure_toolchain_on_path(torch)
    if detect_backend(torch) != "cuda":
        raise RuntimeError("the register-direct routed kernel is CUDA (mma.sync, cp.async)")
    src = os.path.join(os.path.dirname(__file__), "serving", "csrc", "regdirect_routed.cu")
    token = platform_token(torch=torch)
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.expanduser("~/tmp/torch-ext-routed-fused")
    build = os.path.join(root, f"tessera_regdirect_routed_{token}") + GUARDED_BUILD_SUFFIX
    os.makedirs(build, exist_ok=True)
    pin_build_arch(token, torch)
    flags = ["-O3", "-lineinfo", "-std=c++17", *offload_flags(token)]
    with jit_build_lock(build):
        return load(name="tessera_regdirect_routed", sources=[src], build_directory=build,
                    extra_cuda_cflags=flags, verbose=bool(os.environ.get("TESSERA_ROUTED_FUSED_VERBOSE")))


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
        if not isinstance(self.kperm, torch.Tensor) or self.kperm.ndim != 2 or self.kperm.shape[1] != self.ks * GROUPS[self.mode]:
            raise GrammarError(f"kperm width does not match ks {self.ks}")
        validate_planes(self.mode, (
            self.wire, self.expert_word0, self.hist, self.expert_hist0,
            self.rate, self.kperm, self.table, self.wscale,
        ))
        self.zeros = torch.zeros(4096, dtype=torch.uint8, device=self.wire.device)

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


def validate_planes(mode: int, payload) -> tuple[int, int]:
    """Validate packed expert rates, prefix offsets, and wire/hist sizes once on host."""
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
    if not isinstance(kperm, torch.Tensor) or kperm.ndim != 2 or kperm.shape[1] % GROUPS[mode] != 0:
        raise GrammarError("kperm must be a 2D tensor [E, ks * groups]")
    experts, rows, ks = payload_rows_ks(mode, payload)
    if int(table.shape[0]) != experts or int(kperm.shape[0]) != experts:
        raise GrammarError(f"expert count mismatch: table {table.shape[0]}, kperm {kperm.shape[0]}, wscale {experts}")
    if rows <= 0 or rows % TILE != 0:
        raise GrammarError(f"rows must be a positive multiple of {TILE}, got {rows}")
    if not 1 <= ks <= KS_MAX:
        raise GrammarError(f"ks {ks} outside [1, {KS_MAX}]")
    _require_plane("rate", rate, torch.int32, device, length=experts)
    _require_plane("expert_word0", w0, torch.int64, device, length=experts)
    _require_plane("expert_hist0", h0, torch.int64, device, length=experts)
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise GrammarError("validate_planes cannot run during CUDA graph capture")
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
    wire, w0, hist, h0, rate, kperm, table, wscale, zeros, part, arrive = payload
    _, _, ks = payload_rows_ks(mode, payload)
    hint = geom.prefill if l2_hint is None else l2_hint      # activation reuse exists at prefill only
    rw = route_weight if route_weight is not None else torch.empty(0, dtype=torch.float32, device=out.device)
    dbuf = dump if dump is not None else torch.empty(1, dtype=torch.uint8, device=out.device)
    if (x_lo is None) != (a_scale_lo is None):
        raise ValueError("supply x_lo and a_scale_lo together")
    residual = () if x_lo is None else (x_lo, a_scale_lo)
    _ext().forward(mode, geom.route_tiles, dump is not None, wire, w0, hist, h0, rate, kperm, table, wscale,
                   x_zero_row, a_scale, offsets, sorted_routes, rw, item_off, e0, e1, out, part, arrive, dbuf, zeros,
                   ks, top_k, geom.k_parts, a_row_mode, mul_weight, limit, hint, geom.grid, *residual)


class RegDirectClassKernel:
    """The ``routed_class_dispatch.RoutedClassKernel`` binding of this kernel.

    ``parameters["regdirect"]`` maps mode (0 gate/up, 2 down) to one :data:`PAYLOAD_FIELDS`
    tensor payload holding every expert of the layer in storage order, so a span's absolute
    ``start``/``end`` index it directly. Each launch owns its split-K scratch. The claim counter
    is unused: work units are striped over a fixed grid. Set ``two_term_act=True`` (default
    ``False``) to opt into two-term E4M3 activation residual packing on decode superblocks with
    ``<= 4`` routes.
    """

    def __init__(self, experts: int, top_k: int, device, *, two_term_act: bool = False):
        self.two_term_act = two_term_act
        self.experts, self.top_k = experts, top_k
        self.sms = torch.cuda.get_device_properties(torch.device(device)).multi_processor_count

    def geometry(self, mode: int, tokens: int, payload) -> Geometry:
        _, rows, ks = payload_rows_ks(mode, payload)
        return geometry(mode, tokens, self.top_k, rows, self.experts, ks, self.sms)

    def work_shape(self, mode, tokens, index, parameters):
        g = self.geometry(mode, tokens, parameters["regdirect"][mode])
        return g.superblock, g.units_per_item

    def prepare_input(self, x, a_scale, rows, family, device):
        from .errors import GrammarError
        from .routed_fused import quantized_routed_input
        if family == "value":
            raise GrammarError("the register-direct kernel takes E4M3 activations, not the value family")
        if self.two_term_act and x.dtype == torch.bfloat16 and a_scale is None:
            from .two_term_fp8 import quantize_e4m3_two_term
            hi, sh, lo, sl = quantize_e4m3_two_term(x)
            # The dispatcher tracks the lifetime of these two buffers across class streams.
            codes = hi.new_empty((2, hi.shape[0] + 1, hi.shape[1]))
            codes[0, :-1].copy_(hi)
            codes[1, :-1].copy_(lo)
            codes[:, -1].zero_()
            return codes, torch.stack((sh, sl))
        xq, scale = quantized_routed_input(x, a_scale, rows, family, device)
        return with_zero_row(xq), scale

    def launch(self, mode, x, a_scale, *, index, start, end, prefix, counter, routing, parameters, bm,
               work_units, empty_scale, a_row_mode, mul_weight, limit, out):
        from .errors import GrammarError
        payload = parameters["regdirect"][mode]
        g = self.geometry(mode, routing.tokens, payload)
        if (g.superblock, g.units_per_item) != (bm, work_units):
            raise GrammarError(f"launch shape ({bm}, {work_units}) differs from work_shape "
                               f"({g.superblock}, {g.units_per_item})")
        planes = tuple(payload[:len(PAYLOAD_FIELDS)])
        workspace = scratch(g, self.experts, routing.routes, x.device)
        x_lo = a_scale_lo = None
        if x.ndim == 3:
            x, x_lo = x.unbind()
            a_scale, a_scale_lo = a_scale.unbind()
        forward(mode, planes + workspace, g, x, a_scale, routing.offsets, routing.flat_sorted,
                routing.rw_sorted if mul_weight else None, prefix, start, end, out, top_k=routing.top_k,
                a_row_mode=a_row_mode, mul_weight=mul_weight, limit=limit, x_lo=x_lo, a_scale_lo=a_scale_lo)


# ---------------------------------------------------------------------------
# the layer build: fragment-order stacks from the class build's construction planes
# ---------------------------------------------------------------------------
def fragment_stack(mode: int, experts) -> dict:
    """The :class:`FragmentStack` planes of one projection mode.

    ``experts`` yields, per expert in storage order, ``(codes [P, rows, cols], rates,
    start [P, cols] | None, table uint8 [P, 2^14], scale fp32 [P, rows])``: P = 2 (gate, up) for
    mode 0, 1 (down) for mode 2, codes in original column order.  Each is repacked with
    :func:`tessera.fragment_wire.repack_codes` on the codes' device."""
    from .errors import GrammarError
    from .fragment_wire import repack_codes
    group = "gate_up" if mode == 0 else "down"
    wire, hist, w0, h0, rate, kperm, table, wscale = [], [], [], [], [], [], [], []
    wo = ho = 0
    for codes, rates, start, tab, scale in experts:
        fw = repack_codes(codes, tuple(rates), projection_group=group, start_state=start)
        h = int(fw.unit_offsets[0, 0, 0] - fw.expert_offsets[0])
        slot_rates = fw.rates.tolist()
        if len(slot_rates) > KS_MAX:
            raise GrammarError(f"register-direct supports at most {KS_MAX} unit k-steps, got {len(slot_rates)}")
        distinct = sorted(set(slot_rates))
        if len(distinct) > 2:
            raise GrammarError(f"register-direct expert rate profile supports at most two rates, got {tuple(distinct)}")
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
    n_tiles = -(-int(bundle.rows) // window_geometry.TILE_ROWS)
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
    from .errors import GrammarError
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


def _field(c, name):
    return c[name] if isinstance(c, dict) else getattr(c, name)


def build_layer(gate, up, down, classes, device, *, top_k: int, max_tokens: int, two_term_act: bool = False):
    """``(parameters, kernel)`` for ``routed_class_dispatch``: ``parameters["regdirect"]`` maps
    modes 0 and 2 to read-only planes. Each launch sizes its scratch from the current routes.
    The layer builder accepts ``max_tokens`` for compatibility.

    ``gate``/``up``/``down`` are the full storage-ordered construction bundles before retirement
    (TP cut applied); ``classes`` give ``start``, ``end`` and ``q256`` (``w13``: gate, up;
    ``w2``: down), and every expert's actual rates must spend exactly its class's rung.
    ``two_term_act`` (default ``False``) forwards to :class:`RegDirectClassKernel`."""
    from .errors import GrammarError
    from .routed_fused import compose_table8
    n = int(down.experts)
    spans = sorted((int(_field(c, "start")), int(_field(c, "end")), _field(c, "q256")) for c in classes)
    if [s[0] for s in spans] != [0] + [s[1] for s in spans[:-1]] or spans[-1][1] != n:
        raise GrammarError(f"classes {[(a, b) for a, b, _ in spans]} do not tile the {n} experts in order")
    rungs = {}
    for a, b, q in spans:
        for e in range(a, b):
            rungs[e] = (int(q["w13"][0]), int(q["w13"][1]), int(q["w2"][0]))
    tables = tuple(compose_table8(b).to(device) for b in (gate, up, down))
    stacks = {mode: FragmentStack(**planes) for mode, planes in layer_stacks(gate, up, down, tables, rungs).items()}
    kernel = RegDirectClassKernel(n, top_k, device, two_term_act=two_term_act)
    return {"regdirect": {mode: st.planes() for mode, st in stacks.items()}}, kernel
