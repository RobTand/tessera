"""RDNA wave32 window projections over compact channel and group-16 LUT units."""
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import inf, isfinite
from operator import index
from pathlib import Path

from .errors import GrammarError
from .lazy_neg import resolve_neg_float as _resolve_neg
from .rdna_quant import SUPPORTED_RDNA_ARCHS
from .serving.ext import guarded_build_name, jit_build_directory, refuse_build
from .serving.backend import ensure_toolchain_on_path, offload_flags, pin_build_arch, probed_platform_token


@cache
def _load(arch, family):
    import torch
    from torch.utils.cpp_extension import _get_build_directory, load

    root = Path(__file__).resolve().parent / "serving" / "csrc"
    sources = (
        root / "rdna_window.cu",
        root / "rdna_window_reader.cuh",
        root / "rdna_window_prepare.cuh",
        root / "rdna_wmma.cuh",
    )
    files = {path.name: path.read_bytes() for path in sources}
    digest = sha256(b"".join(sha256(data).digest() for data in files.values())).hexdigest()
    name = f"tessera_rdna_window_{arch}_{family}_{digest}"
    build = _get_build_directory(guarded_build_name(name), verbose=False)
    with jit_build_directory(build) as build:
        for filename, data in files.items():
            local = Path(build) / filename
            if not local.exists() or local.read_bytes() != data:
                local.write_bytes(data)
        ensure_toolchain_on_path(torch)
        pin_build_arch(arch, torch)
        return load(name=name, sources=[str(Path(build) / "rdna_window.cu")], build_directory=build,
                    extra_cuda_cflags=[
                        *offload_flags(arch), "-O2", "-fno-fast-math", "-ffp-contract=off",
                        f"-DTESSERA_RDNA_FAMILY={family}"])


def _extension(x, family):
    import torch

    refuse_build("tessera_rdna_window")
    if not x.is_cuda or not torch.version.hip:
        raise ValueError(f"RDNA window requires a ROCm tensor, got {x.device} with HIP={torch.version.hip}")
    arch = probed_platform_token(x.device, torch)
    if arch not in SUPPORTED_RDNA_ARCHS:
        raise ValueError(f"RDNA window requires {sorted(SUPPORTED_RDNA_ARCHS)}, got {arch}")
    return _load(arch, family)


@dataclass(frozen=True)
class Window:
    family: int
    _native: object

    @property
    def table(self):
        """The resident composed table. Pass it to prepare_window to share it."""
        return self._native.table


def prepare_window(unit, *, table=None, tile_seeds=None):
    """Prepare one WindowGemvUnit or WindowLutUnit. Tile seeds use int32 [tiles,K] in original K order.

    Supply a composed table to share its storage with another projection. The E2M1 table holds row pairs.
    """
    from .kernel_window_gemv import require_legacy_word_layout

    rep = unit.rep
    require_legacy_word_layout(rep.word_layout, "rdna_window")
    if getattr(unit, "arity", 1) == 2:
        if unit.half != 16:
            raise ValueError("E2M1 requires group-16 weight scales")
        family = 2
        scale, lut, weight_global = unit.scale_plane, unit.scale_lut, unit.global_scale
        unit_table = unit.codes
    else:
        family = {"value": 0, "e4m3": 1}.get(unit.family)
        if family is None:
            raise ValueError(f"unsupported RDNA window family {unit.family!r}")
        scale, lut, weight_global = unit.scale, None, 1.
        if family == 1 and (unit.native.is_neg() or unit.codes_of_state.is_neg()):
            raise GrammarError("native table and codes_of_state must not be negative views")
        unit_table = unit.table if family == 0 else unit.native[unit.codes_of_state.long()]
    init = unit.initial_state
    if unit.row_offset and init is None and tile_seeds is None:
        raise ValueError("a row cut requires initial_state or tile_seeds")
    extension = _extension(rep.words, family)
    try:
        native = extension.prepare(rep.words, rep.perm, rep.runs, unit_table, scale, lut, init, tile_seeds,
                                   unit.rows, unit.cols, unit.window_bits, weight_global, table)
    except ValueError as error:
        raise GrammarError(str(error)) from error
    return Window(family, native)


def resident_bytes(family, rows, rates, window_bits, *, has_init=False, tile_seeds=False,
                   shared_table=False, routed=False):
    """Price one compact unit before allocation. Set shared_table for a second use of a resident table."""
    if family not in ("TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"):
        raise ValueError(f"unsupported RDNA window family {family!r}")
    rows, window_bits = index(rows), index(window_bits)
    rates = tuple(map(index, rates))
    k = len(rates)
    if not k or k % 16 or rows <= 0 or rows % 4 or window_bits not in range(10, 15):
        raise ValueError("require K divisible by 16, N divisible by 4 and window_bits in 10..14")
    bf16 = family == "TESSERA_BF16_K1"
    pairs = family == "TESSERA_E2M1_K2"
    if any(r not in range(1, (window_bits if bf16 and not routed else 8) + 1) for r in rates):
        raise ValueError("rate outside family or window width")
    tile_rows = 1024 if pairs else 512
    tiles = (rows + tile_rows - 1) // tile_rows
    body = tiles * 16 * sum(rates) * 4
    history = 4 * k * (tiles if tile_seeds else int(has_init))
    table = 0 if shared_table else (1 << window_bits) * (2 if bf16 else 1)
    scale = (k // 16) * (rows // 2) + 16 if pairs else 4 * rows
    return body + history + (k // 16) * 33 * 4 + table + scale


def prepared_bytes(*windows):
    """Count each backing allocation held by these prepared weights once."""
    from .serving.residency import resident_storage_bytes

    return resident_storage_bytes(("RDNA weight", t) for w in windows for t in w._native.tensors())


@dataclass(frozen=True)
class Routes:
    _order: object
    _schedule: object
    top_k: int

    @property
    def _bounds(self):
        return self._schedule[0]


def route_plan(expert_ids, num_experts):
    """Group flat slots by expert. Preserve slot order within each expert."""
    import torch

    if expert_ids.ndim != 2 or expert_ids.size(1) == 0 or num_experts <= 0:
        raise ValueError("expert_ids must be [tokens,top_k] with positive top_k and num_experts")
    if expert_ids.dtype not in (torch.int32, torch.int64) or expert_ids.numel() > 2**31 - 1:
        raise ValueError("expert_ids must contain int32 or int64 indices and fit int32 slot counts")
    ids, order = expert_ids.flatten().sort(stable=True)
    keys = torch.arange(num_experts + 1, dtype=ids.dtype, device=ids.device)
    bounds = torch.searchsorted(ids, keys, out_int32=True).cpu()
    if int(bounds[0]) or int(bounds[-1]) != ids.numel():
        raise ValueError("expert_ids outside [0,num_experts)")
    # The grouped launch copies one prefix with its expert descriptors. Empty experts add no blocks.
    sizes = torch.tensor([16, 32, 64], dtype=torch.int64, device="cpu")[:, None]
    schedule = bounds.new_zeros((4, num_experts + 1))
    schedule[0] = bounds
    schedule[1:, 1:] = ((bounds.diff() + sizes - 1) // sizes).cumsum(1)
    return Routes(order.int(), schedule, expert_ids.size(1))


def _project(x, gate, up, routes, op, source, a_scale, input_global, a4_mode, limit, route_weight):
    if not gate or any(w.family != gate[0].family for w in (*gate, *up)):
        raise ValueError("provide at least one expert and use one family per launch")
    family = gate[0].family
    if not (isinstance(input_global, (int, float)) and not isinstance(input_global, bool)
            and isfinite(input_global) and input_global > 0):
        raise GrammarError("input_global must be finite and positive")
    if family != 2 and input_global != 1.:
        raise GrammarError("input_global must equal 1 for BF16 and E4M3")
    if a4_mode not in ("grouped", "folded") or (a4_mode == "folded" and family != 2):
        raise ValueError("a4_mode must be grouped, or folded for E2M1")
    ext = _extension(x, family)
    return ext.project(_resolve_neg(x), [w._native for w in gate], [w._native for w in up], _resolve_neg(a_scale),
        routes._order if routes else None, routes._schedule if routes else None, _resolve_neg(route_weight),
        routes.top_k if routes else 1, op, source, limit, input_global, a4_mode == "folded")


def dense(x, weight, *, a_scale=None, input_global=1., a4_mode="grouped"):
    """Return a BF16 [M,N] projection. A4 accepts packed codes and linear UE4M3 scale bytes."""
    return _project(x, (weight,), (), None, 0, 0, a_scale, input_global, a4_mode, 0., None)


def routed_gate_up(x, gates, ups, routes, *, a_scale=None, input_global=1., a4_mode="grouped",
                   fused=True, limit=inf):
    """Return sorted SwiGLU rows, or flat [routes,2*N] gate/up projections with fused=False."""
    from .native_window_moe import checked_swiglu_limit

    checked = checked_swiglu_limit(None if limit == inf else limit)
    return _project(x, gates, ups, routes, 2 if fused else 1, 0, a_scale, input_global,
                    a4_mode, inf if checked is None else checked, None)


def routed_down(x, weights, routes, *, a_scale=None, input_global=1., a4_mode="grouped",
                sorted_input=True, route_weight=None):
    """Write BF16 flat slots. Accept sorted or flat activation rows and optional flat route weights."""
    return _project(x, weights, (), routes, 0, 1 if sorted_input else 2, a_scale, input_global,
                    a4_mode, 0., route_weight)


def token_sum(routed, top_k):
    """Add flat BF16 slots in ascending top-k order and return BF16 [tokens,N]."""
    ext = _extension(routed, 0)
    return ext.token_sum(_resolve_neg(routed), top_k, None)


def token_sum_shared(routed, top_k, shared):
    """Add shared BF16 expert output after the routed BF16 rounding boundary."""
    ext = _extension(routed, 0)
    return ext.token_sum(_resolve_neg(routed), top_k, _resolve_neg(shared))
