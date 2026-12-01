"""RDNA wave32 window projections over compact channel and group-16 LUT units."""
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from operator import index
from pathlib import Path

from .jit_build_lock import GUARDED_BUILD_SUFFIX, jit_build_lock
from .load_built import refuse_build
from .serving.backend import ensure_toolchain_on_path, offload_flags, pin_build_arch, probed_platform_token


@cache
def _load(arch, family):
    import torch
    from torch.utils.cpp_extension import _get_build_directory, load

    root = Path(__file__).resolve().parent / "serving" / "csrc"
    files = {name: (root / name).read_bytes() for name in
             ("rdna_window.cu", "rdna_window_reader.cuh", "rdna_quant.cuh", "rdna_wmma.cuh")}
    digest = sha256(b"".join(sha256(data).digest() for data in files.values())).hexdigest()
    name = f"tessera_rdna_window_{arch}_{family}_{digest}"
    build = _get_build_directory(name + GUARDED_BUILD_SUFFIX, verbose=False)
    with jit_build_lock(build):
        for filename, data in files.items():
            local = Path(build) / filename
            if not local.exists() or local.read_bytes() != data:
                local.write_bytes(data)
        ensure_toolchain_on_path(torch)
        pin_build_arch(arch, torch)
        return load(name=name, sources=[str(Path(build) / "rdna_window.cu")], build_directory=build,
                    keep_intermediates=False, extra_cuda_cflags=[
                        *offload_flags(arch), "-O2", "-fno-fast-math", "-ffp-contract=off",
                        f"-DTESSERA_RDNA_FAMILY={family}"])


def _extension(x, family):
    import torch

    refuse_build("tessera_rdna_window")
    if not x.is_cuda or not torch.version.hip:
        raise ValueError(f"RDNA window requires a ROCm tensor, got {x.device} with HIP={torch.version.hip}")
    arch = probed_platform_token(x.device, torch)
    if arch not in {"gfx1151", "gfx1201"}:
        raise ValueError(f"RDNA window requires gfx1151 or gfx1201, got {arch}")
    return _load(arch, family)


@dataclass(frozen=True)
class Window:
    family: int
    _native: object


def prepare_window(unit, *, table=None, tile_seeds=None):
    """Prepare one WindowGemvUnit or WindowLutUnit. Tile seeds use int32 [tiles,K] in original K order.

    Supply a composed table to share its storage with another projection. The E2M1 table holds row pairs.
    """
    rep = unit.rep
    if getattr(unit, "arity", 1) == 2:
        if unit.half != 16:
            raise ValueError("E2M1 requires group-16 weight scales")
        family = 2
        scale, lut, weight_global = unit.scale_plane, unit.scale_lut, unit.global_scale
        if table is None:
            table = unit.codes
    else:
        family = {"value": 0, "e4m3": 1}.get(unit.family)
        if family is None:
            raise ValueError(f"unsupported RDNA window family {unit.family!r}")
        scale, lut, weight_global = unit.scale, None, 1.
        if table is None:
            table = unit.table if family == 0 else unit.native[unit.codes_of_state.long()]
    init = unit.initial_state if tile_seeds is None else None
    if unit.row_offset and init is None and tile_seeds is None:
        raise ValueError("a row cut requires initial_state or tile_seeds")
    native = _extension(rep.words, family).prepare(rep.words, rep.perm, rep.runs, table, scale, lut, init,
                                                   tile_seeds, unit.rows, unit.cols, unit.window_bits, weight_global)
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
    """Count the distinct byte ranges read by prepared weights.

    Each tile has 16 * sum(rates) body dwords. Optional seeds add K dwords per tile.
    Each original group of 16 columns has 33 descriptor dwords. Count tables, scales, LUTs and initial states once.
    """
    ranges = {}
    for window in windows:
        for t in window._native.tensors():
            start = t.data_ptr()
            ranges.setdefault(t.device, []).append((start, start + t.numel() * t.element_size()))
    total = 0
    for spans in ranges.values():
        end = 0
        for lo, hi in sorted(spans):
            total += max(0, hi - max(lo, end))
            end = max(end, hi)
    return total


@dataclass(frozen=True)
class Routes:
    _order: object
    _bounds: object
    top_k: int


def route_plan(expert_ids, num_experts):
    """Group flat slots by expert. Preserve slot order within each expert."""
    import torch

    if expert_ids.ndim != 2 or expert_ids.size(1) == 0 or num_experts <= 0:
        raise ValueError("expert_ids must be [tokens,top_k] with positive top_k and num_experts")
    if expert_ids.dtype not in (torch.int32, torch.int64) or expert_ids.numel() > 2**31 - 1:
        raise ValueError("expert_ids must contain int32 or int64 indices and fit int32 slot counts")
    ids, order = expert_ids.flatten().sort(stable=True)
    if ids.numel() and (int(ids[0]) < 0 or int(ids[-1]) >= num_experts):
        raise ValueError("expert_ids outside [0,num_experts)")
    keys = torch.arange(num_experts + 1, dtype=ids.dtype, device=ids.device)
    return Routes(order.int(), torch.searchsorted(ids, keys, out_int32=True), expert_ids.size(1))


def _project(x, gate, up, routes, op, source, a_scale, input_global, a4_mode, limit, route_weight):
    if not gate or any(w.family != gate[0].family for w in (*gate, *up)):
        raise ValueError("provide at least one expert and use one family per launch")
    family = gate[0].family
    if a4_mode not in ("grouped", "folded") or (a4_mode == "folded" and family != 2):
        raise ValueError("a4_mode must be grouped, or folded for E2M1")
    return _extension(x, family).project(x, [w._native for w in gate], [w._native for w in up], a_scale,
        routes._order if routes else None, routes._bounds if routes else None, route_weight,
        routes.top_k if routes else 1, op, source, limit, input_global, a4_mode == "folded")


def dense(x, weight, *, a_scale=None, input_global=1., a4_mode="grouped"):
    """Return a BF16 [M,N] projection. A4 accepts packed codes and linear UE4M3 scale bytes."""
    return _project(x, (weight,), (), None, 0, 0, a_scale, input_global, a4_mode, 0., None)


def routed_gate_up(x, gates, ups, routes, *, a_scale=None, input_global=1., a4_mode="grouped",
                   fused=True, limit=float("inf")):
    """Return sorted SwiGLU rows, or flat [routes,2*N] gate/up projections with fused=False."""
    return _project(x, gates, ups, routes, 2 if fused else 1, 0, a_scale, input_global, a4_mode, limit, None)


def routed_down(x, weights, routes, *, a_scale=None, input_global=1., a4_mode="grouped",
                sorted_input=True, route_weight=None):
    """Write BF16 flat slots. Accept sorted or flat activation rows and optional flat route weights."""
    return _project(x, weights, (), routes, 0, 1 if sorted_input else 2, a_scale, input_global,
                    a4_mode, 0., route_weight)


def token_sum(routed, top_k):
    """Add flat BF16 slots in ascending top-k order and return BF16 [tokens,N]."""
    return _extension(routed, 0).token_sum(routed, top_k, None)


def token_sum_shared(routed, top_k, shared):
    """Add shared BF16 expert output after the routed BF16 rounding boundary."""
    return _extension(routed, 0).token_sum(routed, top_k, shared)
