"""Shared RDNA target gating, eligibility, and grouped-bundle unpacking."""
from __future__ import annotations

from math import isfinite

import torch

from ..errors import GrammarError
from ..rdna_regdirect_launch import (
    LANE_RDNA_REGDIRECT,
    RDNA_DENSE_A4_PAIR,
    RDNA_DENSE_BF16_PAIR,
    RDNA_DENSE_FP8_PAIR,
    RDNA_DENSE_FP8_T2_PAIR,
    RDNA_REGDIRECT_PLATFORMS,
    RDNA_ROUTED_A4_PAIR,
    RDNA_ROUTED_BF16_PAIR,
    RDNA_ROUTED_FP8_PAIR,
    RDNA_ROUTED_FP8_T2_PAIR,
)
from . import backend as _backend

__all__ = [
    "LANE_RDNA_REGDIRECT",
    "canonical_device",
    "is_rdna_device",
    "rdna_launch_pair",
    "rdna_unit_refusal",
    "require_positive_global",
    "require_rdna_device",
    "units_from_grouped_bundle",
]

_RDNA_FAMILIES = ("value", "e4m3", "e2m1")


def canonical_device(device) -> torch.device:
    dev = torch.device("cuda" if device is None else device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _probe_rdna_arch(device) -> str | None:
    if device is None:
        return None
    dev = canonical_device(device)
    if dev.type != "cuda" or not getattr(torch.version, "hip", None):
        return None
    try:
        return _backend.probed_platform_token(dev, torch)
    except Exception:  # noqa: BLE001 -- absent or unprobed ROCm device
        return None


def is_rdna_device(device) -> bool:
    """Return True iff ``device`` is a ROCm device on a supported RDNA target."""
    return _probe_rdna_arch(device) in RDNA_REGDIRECT_PLATFORMS


def require_rdna_device(device, context: str = "RDNA dispatch") -> str:
    """Require a ROCm device on a supported RDNA architecture, ignoring overrides."""
    if device is None:
        raise ValueError(f"{context}: RDNA register-direct requires a ROCm device, got None")
    dev = canonical_device(device)
    if dev.type != "cuda" or not getattr(torch.version, "hip", None):
        raise ValueError(
            f"{context}: RDNA register-direct requires a ROCm device, got {dev} (HIP={torch.version.hip!r})"
        )
    arch = _backend.probed_platform_token(dev, torch)
    if arch not in RDNA_REGDIRECT_PLATFORMS:
        allowed = ", ".join(sorted(RDNA_REGDIRECT_PLATFORMS))
        raise ValueError(
            f"{context}: RDNA register-direct requires one of {{{allowed}}}, got {arch}"
        )
    return arch


def rdna_launch_pair(family: str, *, structure: str, two_term: bool = False) -> tuple[str, str]:
    """Return the canonical ``(symbol, decoder)`` pair for an RDNA serving launch."""
    if two_term:
        if family != "e4m3":
            raise ValueError(f"RDNA two-term activations support e4m3 only, got {family!r}")
        if structure == "dense":
            return RDNA_DENSE_FP8_T2_PAIR
        if structure == "routed_moe":
            return RDNA_ROUTED_FP8_T2_PAIR
        raise ValueError(f"unsupported RDNA structure {structure!r}")
    table = {
        ("value", "dense"): RDNA_DENSE_BF16_PAIR,
        ("e4m3", "dense"): RDNA_DENSE_FP8_PAIR,
        ("e2m1", "dense"): RDNA_DENSE_A4_PAIR,
        ("value", "routed_moe"): RDNA_ROUTED_BF16_PAIR,
        ("e4m3", "routed_moe"): RDNA_ROUTED_FP8_PAIR,
        ("e2m1", "routed_moe"): RDNA_ROUTED_A4_PAIR,
    }
    pair = table.get((family, structure))
    if pair is None:
        raise ValueError(f"unsupported RDNA launch ({family!r}, {structure!r})")
    return pair


def rdna_unit_refusal(unit, *, family: str) -> str | None:
    """Return why a compact unit cannot run on RDNA register-direct, or ``None``."""
    if family not in _RDNA_FAMILIES:
        return f"unsupported RDNA family {family!r}"
    rows = int(getattr(unit, "rows", 0))
    cols = int(getattr(unit, "cols", 0))
    if rows <= 0 or cols <= 0:
        return f"rows ({rows}) and cols ({cols}) must be positive"
    if cols % 16:
        return f"columns ({cols}) must be a multiple of 16"
    window_bits = getattr(unit, "window_bits", None)
    if type(window_bits) is not int or not 10 <= window_bits <= 14:
        return f"window_bits must be an integer in 10..14, got {window_bits!r}"
    rep = getattr(unit, "rep", None)
    if rep is None:
        return "unit is missing repacked tile words"
    if getattr(rep, "word_layout", "legacy") != "legacy":
        return f"RDNA repacking requires legacy word layout, got {rep.word_layout!r}"
    rates = tuple(rep.rates)
    if len(rates) != cols:
        return f"rate schedule length {len(rates)} disagrees with cols {cols}"
    for group in range(0, cols, 16):
        r0 = rates[group]
        if type(r0) is not int or not 1 <= r0 <= 8:
            return f"rate {r0!r} at column {group} is outside RDNA's supported 1..8 range"
        if any(r != r0 for r in rates[group:group + 16]):
            return f"rate changes inside 16-column group {group // 16}"
    if getattr(unit, "row_offset", 0) and getattr(unit, "initial_state", None) is None:
        return "a row cut requires initial_state"
    if family == "e2m1":
        if not hasattr(unit, "scale_plane"):
            return "e2m1 requires a WindowLutUnit with scale_plane"
        if getattr(unit, "arity", None) != 2 or getattr(unit, "half", None) != 16:
            return (
                f"e2m1 requires arity=2 and half=16, got arity={getattr(unit, 'arity', None)!r} "
                f"half={getattr(unit, 'half', None)!r}"
            )
        if rows % 2:
            return f"e2m1 rows ({rows}) must be a multiple of 2"
        gs = float(getattr(unit, "global_scale", 0.0))
        if not (isfinite(gs) and gs > 0.0):
            return f"e2m1 weight global_scale must be finite positive, got {gs!r}"
    else:
        if getattr(unit, "family", None) != family or getattr(unit, "arity", 1) != 1:
            return f"expected family {family!r} with arity 1"
    return None


def gather_fake(ids: torch.Tensor, kperm: torch.Tensor) -> torch.Tensor:
    """Shape, dtype and device of a vocabulary gather: BF16 [*ids.shape, 16 * groups]."""
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"embedding token IDs require int32 or int64, got {ids.dtype}")
    if ids.device != kperm.device or kperm.ndim != 2 or kperm.shape[0] != 1:
        raise ValueError("RDNA gather needs one expert's planes on the ids device")
    return ids.new_empty((*ids.shape, 16 * kperm.shape[1]), dtype=torch.bfloat16)


def require_positive_global(value, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    out = float(value)
    if not (isfinite(out) and out > 0.0):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return out


def units_from_grouped_bundle(bundle, context: str) -> list:
    """Recover per-expert compact units from one ``PreparedGroupedWindowGemm``."""
    from ..compact_prep import WindowLutUnit
    from ..kernel_window_gemv import Repacked, WindowGemvUnit, default_plan
    from ..window_geometry import TILE_ROWS

    layout = str(getattr(bundle, "word_layout", "legacy"))
    if layout != "legacy":
        raise GrammarError(f"{context}: RDNA repacking requires legacy word layout, got {layout!r}")
    if bundle.perm_all is None or bundle.runs_all is None:
        raise GrammarError(f"{context}: grouped bundle retired its perm/runs planes")

    family = str(bundle.family)
    experts = int(bundle.experts)
    rows = int(bundle.rows)
    cols = int(bundle.cols)
    wb = int(bundle.window_bits)
    code_rows = rows // 2 if family == "e2m1" else rows
    n_tiles = (code_rows + TILE_ROWS - 1) // TILE_ROWS
    rows_p = n_tiles * TILE_ROWS
    words_flat = bundle.words_all.ndim == 1
    runs_flat = bundle.runs_all.ndim == 2
    word_off = bundle.word_off.tolist()
    total_words = bundle.total_words.tolist()
    tile_words = bundle.tile_words.tolist()
    run_off = bundle.run_off.tolist()
    has_init = bundle.has_init.tolist()

    units = []
    for e in range(experts):
        words_e = (
            bundle.words_all[int(word_off[e]):int(word_off[e]) + int(total_words[e])].contiguous()
            if words_flat else bundle.words_all[e].contiguous()
        )
        runs_e = (
            bundle.runs_all[int(run_off[e]):int(run_off[e + 1])].contiguous()
            if runs_flat else bundle.runs_all[e].contiguous()
        )
        perm_e = bundle.perm_all[e].contiguous()
        perm_list = perm_e.tolist()
        rates_list = [0] * cols
        for rate, col0, ncols, _word0 in runs_e.tolist():
            for j in range(int(ncols)):
                rates_list[int(perm_list[int(col0) + j])] = int(rate)
        if any(r <= 0 for r in rates_list):
            raise GrammarError(f"{context} expert {e}: run table does not cover all {cols} columns")
        rates = tuple(rates_list)
        rep = Repacked(
            words=words_e, perm=perm_e, runs=runs_e, rates=rates,
            tile_words=int(tile_words[e]), n_tiles=n_tiles,
            rows=code_rows, rows_p=rows_p, cols=cols, word_layout="legacy",
        )
        if int(has_init[e]) != 0:
            # ``init_all[e]`` is stored in permuted column order (tessera#729);
            # invert ``perm_e`` so original-order repacking sees each column's state.
            # ``GroupedWindowGemmBundle`` does not retain the exact row index, so
            # ``row_offset = 1`` acts as the nonzero start-state flag read at repack.
            init_orig = torch.empty((cols,), dtype=torch.int32, device=bundle.init_all.device)
            init_orig[perm_e.long()] = bundle.init_all[e].to(torch.int32)
            row_offset = 1
        else:
            init_orig = torch.zeros((cols,), dtype=torch.int32, device=bundle.init_all.device)
            row_offset = 0

        if family == "e2m1":
            units.append(WindowLutUnit(
                rep=rep,
                codes=bundle.codes_all[e].contiguous(),
                scale_plane=bundle.scale_plane_all[e].contiguous(),
                scale_lut=bundle.scale_lut_all[e].contiguous(),
                global_scale=float(bundle.global_all[e].item()),
                window_bits=wb, rows=rows, cols=cols, arity=2, half=16,
                initial_state=init_orig, row_offset=row_offset,
            ))
        else:
            plan = default_plan(rep.rows, rep.cols, 1, table_dtype=torch.bfloat16, window_bits=wb)
            if family == "value":
                table_e = bundle.table_all[e].contiguous()
                codes_e = None
                native_e = None
            else:
                codes_e = bundle.codes_all[e].contiguous()
                native_e = bundle.native_all[e].contiguous()
                table_e = torch.empty(0, dtype=torch.bfloat16, device=words_e.device)
            units.append(WindowGemvUnit(
                rep=rep, table=table_e, scale=bundle.scale_all[e].contiguous(),
                window_bits=wb, plan=plan, codes_of_state=codes_e, native=native_e,
                family=family, initial_state=init_orig, row_offset=row_offset,
            ))
    return units
