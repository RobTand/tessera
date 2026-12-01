"""Standalone TESSERA_E4M3_K1 operations for gfx1151 and gfx1201."""
from functools import cache
from hashlib import sha256
from math import inf, isfinite
from operator import index
from pathlib import Path

import torch

from .errors import GrammarError
from .jit_build_lock import GUARDED_BUILD_SUFFIX, jit_build_lock
from .load_built import refuse_build
from .rdna_fragment_wire import _group_rates, _projection_count, _window, table_view
from .serving.backend import ensure_toolchain_on_path, offload_flags, pin_build_arch, probed_platform_token


def _count(value, field):
    try:
        return index(value)
    except TypeError:
        raise GrammarError(f"RDNA {field} must be an integer") from None


def lds_bytes(window_bits, tables_per_expert):
    """Per workgroup, in bytes. The activation panel holds 16 rows of 16 E4M3FN bytes."""
    tables_per_expert = _count(tables_per_expert, "tables_per_expert")
    if tables_per_expert not in (1, 2):
        raise GrammarError("RDNA LDS needs one or two tables per expert")
    return 256 + tables_per_expert * _window(window_bits)


def resident_bytes(rows, rates, *, projection_group, window_bits, experts=None, table_experts=None, tables_per_expert=None):
    """Price the packed projection stack, including tables and FP32 row scales.

    For E experts, P projections, G groups, and T=ceil(N/64), dwords take
    128*T*P*sum(R[e,g]) bytes. Seeds take 128*T*P*E*G bytes. Permutations and
    rate prefixes take 4*E*(2*G+1) bytes. Expert offsets take 8*(E+1) bytes.
    Add Et*Pt*2**L table bytes and 4*E*P*N scale bytes. Et=1 or Pt=1 shares
    the corresponding table axis. Activations, route indices and outputs belong to the request.
    """
    groups = _group_rates(rates)
    rows = _count(rows, "rows")
    e = len(groups) if experts is None else _count(experts, "experts")
    p = _projection_count(projection_group)
    te = e if table_experts is None else _count(table_experts, "table_experts")
    nt = p if tables_per_expert is None else _count(tables_per_expert, "tables_per_expert")
    if rows <= 0 or e <= 0 or len(groups) not in (1, e) or te not in (1, e) or nt not in (1, p):
        raise GrammarError("invalid RDNA rows, expert schedules or physical table counts")
    g, tiles = groups.shape[1], (rows + 63) // 64
    rate_sum = int(groups.sum()) * (e // len(groups))
    return (128 * tiles * p * (rate_sum + e * g) + 4 * e * (2 * g + 1) + 8 * (e + 1)
            + te * nt * _window(window_bits) + 4 * e * p * rows)


@cache
def _load(arch):
    from torch.utils.cpp_extension import _get_build_directory, load

    csrc = Path(__file__).resolve().parent / "serving" / "csrc"
    files = (csrc / "rdna_regdirect.cu", csrc / "rdna_wmma.cuh")
    contents = [path.read_bytes() for path in files]
    digest = sha256(b"".join(sha256(data).digest() for data in contents)).hexdigest()
    name = f"tessera_rdna_regdirect_{arch}_{digest}"
    build = _get_build_directory(name + GUARDED_BUILD_SUFFIX, verbose=False)
    with jit_build_lock(build):
        for path, data in zip(files, contents):
            local = Path(build) / path.name
            if not local.exists() or local.read_bytes() != data:
                local.write_bytes(data)
        ensure_toolchain_on_path(torch)
        pin_build_arch(arch, torch)
        return load(name=name, sources=[str(Path(build) / files[0].name)], build_directory=build,
                    extra_cuda_cflags=[*offload_flags(arch), "-O2", "-fno-fast-math", "-ffp-contract=off"],
                    keep_intermediates=False)


def _extension(x):
    refuse_build("tessera_rdna_regdirect")
    if not x.is_cuda or not torch.version.hip:
        raise ValueError(f"RDNA register-direct requires a ROCm tensor, got {x.device} with HIP={torch.version.hip}")
    arch = probed_platform_token(x.device, torch)
    if arch not in {"gfx1151", "gfx1201"}:
        raise ValueError(f"RDNA register-direct requires gfx1151 or gfx1201, got {arch}")
    return _load(arch)


def route(expert_ids, routing_weights, experts):
    """Build the sorted route index and its prefix of 16-route blocks on the activation device."""
    from .routed_fused import _routing_tables

    return _routing_tables(expert_ids, routing_weights, experts, expert_ids.device, (16,))


def _weights(wire, tables):
    e, _, p = wire.seeds.shape[:3]
    return (*wire.planes(), table_view(tables, e, p, wire.window_bits))


def dump(wire, tables):
    """Decode every expert to E4M3FN bytes in original [E,P,N,K] order."""
    ext = _extension(wire.words)
    e, _, p, g = wire.seeds.shape[:4]
    out = torch.empty((e, p, wire.rows, 16 * g), device=wire.words.device, dtype=torch.uint8)
    ext.run(_weights(wire, tables), (), (), out, wire.rows, wire.window_bits, 1, 0, inf)
    return out


def forward(wire, tables, w_scale, x, a_scale, *, routing=None, a_row_mode=None, mul_weight=None, limit=inf):
    """Compute gate/up (P=2) or down (P=1). Dense calls use E=1 and omit routing.

    Supply contiguous E4M3FN activation bytes and FP32 scales. Gate/up writes sorted routes.
    Down writes flat routes and by default multiplies their sorted route weights.
    Activation row modes 0, 1 and 2 read token, sorted-route and flat-route rows respectively.
    """
    ext = _extension(x)
    p = wire.seeds.shape[2]
    if x.ndim != 2 or x.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise GrammarError("RDNA W4A8 requires E4M3FN [rows, K] activations or their uint8 bytes")
    if routing is None:
        routes, top, route_index = x.shape[0], 1, []
    else:
        routes, top = routing.routes, routing.top_k
        route_index = [routing.offsets, routing.flat_sorted, routing.superblocks(16)]
    if a_row_mode is None:
        a_row_mode = int(routing is not None and p == 1)
    if mul_weight is None:
        mul_weight = routing is not None and p == 1
    if mul_weight:
        if routing is None or p != 1:
            raise GrammarError("route weights require routed down")
        route_index.append(routing.rw_sorted)
    out = torch.empty((routes, wire.rows), device=x.device, dtype=torch.bfloat16)
    ext.run(_weights(wire, tables), (x.view(torch.uint8), a_scale, w_scale), route_index, out,
            wire.rows, wire.window_bits, top, a_row_mode, limit if isfinite(limit) else inf)
    return out


def token_sum(routed, top_k, *, shared=None):
    """Sum flat BF16 routes in top-k order. Round the routed sum before a shared BF16 add."""
    ext = _extension(routed)
    if routed.ndim != 2 or top_k < 1 or routed.shape[0] % top_k:
        raise GrammarError("routed needs [tokens * top_k, width] and a positive top_k")
    out = routed.new_empty((routed.shape[0] // top_k, routed.shape[1]))
    ext.reduce(routed, () if shared is None else (shared,), out, top_k)
    return out


def token_sum_shared(routed, shared, top_k):
    return token_sum(routed, top_k, shared=shared)
