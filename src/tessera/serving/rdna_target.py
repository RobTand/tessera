"""Shared RDNA target gating, eligibility, and grouped-bundle unpacking."""
from __future__ import annotations

import hashlib
from math import isfinite

import torch

from ..errors import GrammarError
from ..e2m1_scale_groups import scale_group_reason
from ..rdna_regdirect_launch import (
    LANE_RDNA_REGDIRECT,
    RDNA_DENSE_A4_PAIR, RDNA_DENSE_A4_BF16_PAIR,
    RDNA_DENSE_BF16_PAIR,
    RDNA_DENSE_FP8_PAIR,
    RDNA_DENSE_FP8_T2_PAIR,
    RDNA_REGDIRECT_PLATFORMS,
    RDNA_ROUTED_A4_PAIR, RDNA_ROUTED_A4_BF16_PAIR,
    RDNA_ROUTED_BF16_PAIR,
    RDNA_ROUTED_FP8_PAIR,
    RDNA_ROUTED_FP8_T2_PAIR,
    rdna_window_layout_reason,
)
from ..table_plan import rdna_routed_table_plan, rdna_table_bank_plan
from . import backend as _backend

__all__ = [
    "LANE_RDNA_REGDIRECT",
    "canonical_device",
    "is_rdna_device",
    "pack_routed_stacks",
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


def rdna_launch_pair(family: str, *, structure: str, two_term: bool = False, w4a16: bool = False) -> tuple[str, str]:
    """Return the canonical ``(symbol, decoder)`` pair for an RDNA serving launch."""
    if w4a16 and (family != "e2m1" or two_term):
        raise ValueError("W4A16 requires e2m1 weights and unquantized BF16 inputs")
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
        ("e2m1", "dense"): RDNA_DENSE_A4_BF16_PAIR if w4a16 else RDNA_DENSE_A4_PAIR,
        ("value", "routed_moe"): RDNA_ROUTED_BF16_PAIR,
        ("e4m3", "routed_moe"): RDNA_ROUTED_FP8_PAIR,
        ("e2m1", "routed_moe"): RDNA_ROUTED_A4_BF16_PAIR if w4a16 else RDNA_ROUTED_A4_PAIR,
    }
    pair = table.get((family, structure))
    if pair is None:
        raise ValueError(f"unsupported RDNA launch ({family!r}, {structure!r})")
    return pair


def rdna_unit_refusal(unit, *, family: str) -> str | None:
    """Return why a compact unit cannot run on RDNA register-direct, or ``None``."""
    if family not in _RDNA_FAMILIES:
        return f"unsupported RDNA family {family!r}"
    rep = getattr(unit, "rep", None)
    if rep is None:
        return "unit is missing repacked tile words"
    if getattr(rep, "word_layout", "legacy") != "legacy":
        return f"RDNA repacking requires legacy word layout, got {rep.word_layout!r}"
    reason = rdna_window_layout_reason(
        int(getattr(unit, "rows", 0)), int(getattr(unit, "cols", 0)),
        getattr(unit, "window_bits", None), tuple(rep.rates), paired=family == "e2m1")
    if reason is not None:
        return reason
    if getattr(unit, "row_offset", 0) and getattr(unit, "initial_state", None) is None:
        return "a row cut requires initial_state"
    if family == "e2m1":
        from ..window_geometry import TILE_ROWS
        if rep.rows_p != rep.n_tiles * TILE_ROWS:
            return (f"RDNA repacking reads whole {TILE_ROWS}-tuple tiles, and this unit's last tile holds "
                    f"{rep.rows_p - (rep.n_tiles - 1) * TILE_ROWS} (a CUDA E2M1 unit, ``routed_fused_e2m1.e2m1_tail``)")
        if not hasattr(unit, "scale_plane"):
            return "e2m1 requires a WindowLutUnit with scale_plane"
        if getattr(unit, "arity", None) != 2:
            return "e2m1 requires arity=2"
        if reason := scale_group_reason(unit.cols, getattr(unit, "half", None)):
            return reason
        gs = float(getattr(unit, "global_scale", 0.0))
        if not (isfinite(gs) and gs > 0.0):
            return f"e2m1 weight global_scale must be finite positive, got {gs!r}"
    else:
        if getattr(unit, "family", None) != family or getattr(unit, "arity", 1) != 1:
            return f"expected family {family!r} with arity 1"
        mx = getattr(unit, "mx_scale", None)
        if mx is not None:
            from ..manifest import MX_FP8_TIER_KS

            k, rows, cols = getattr(unit, "scale_group_k", None), int(unit.rows), int(unit.cols)
            if k not in MX_FP8_TIER_KS or cols % k:
                return f"RDNA MX needs scale_group_k in {MX_FP8_TIER_KS} dividing {cols} columns, got {k!r}"
            if mx.dtype != torch.uint8 or tuple(mx.shape) != (rows, cols // k) or not mx.is_contiguous():
                return f"RDNA MX requires contiguous uint8 [{rows}, {cols // k}]"
    return None


def require_positive_global(value, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    out = float(value)
    if not (isfinite(out) and out > 0.0):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return out


def pack_routed_stacks(gate_units, up_units, down_units, *, repack, table):
    """Pack the ``w13`` and ``w2`` stacks of a routed RDNA MoE, holding each decode table once.

    ``table(unit)`` is the tensor whose bytes the unit's launch reads.  The banks are
    planned over the SHA-256 of those bytes (the
    ``unit_codec.served_table_sha256`` key), the rule the exporter prices by.  ``repack``
    packs one stack; when the plan shares, ``w2`` takes the ``w13`` tensor itself.
    """
    keys = [[hashlib.sha256(table(unit).resolve_neg().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
             for unit in units] for units in (gate_units, up_units, down_units)]
    if hasattr(gate_units[0], "scale_plane"):
        experts13, tables13, experts2, shared, idx13, idx2 = rdna_table_bank_plan(keys)
        w13 = repack(list(zip(gate_units, up_units)), table_experts=experts13,
                     tables_per_expert=tables13, table_index=idx13)
        w2 = repack([(unit,) for unit in down_units], table_experts=experts2,
                    tables=w13.tables if shared else None, table_index=idx2)
        return w13, w2
    experts13, tables13, experts2, shared = rdna_routed_table_plan(keys)
    w13 = repack(list(zip(gate_units, up_units)), table_experts=experts13, tables_per_expert=tables13)
    w2 = repack([(unit,) for unit in down_units], **({"tables": w13.tables} if shared else {"table_experts": experts2}))
    return w13, w2


def units_from_grouped_bundle(bundle, context: str) -> list:
    """Recover per-expert compact units from one ``PreparedGroupedWindowGemm``."""
    from ..compact_prep import WindowLutUnit
    from ..kernel_window_gemv import Repacked, WindowGemvUnit, default_plan
    from ..window_geometry import TILE_ROWS

    if getattr(bundle, "expert_halves", None) is not None:
        raise ValueError(f"{context}: RDNA requires uniform scale_group_k within each projection")
    mx_all = getattr(bundle, "mx_scale_all", None)
    if mx_all is not None and bundle.expert_scale_group_ks is not None:
        raise GrammarError(f"{context}: RDNA requires one MX scale_group_k per projection")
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
        if int(total_words[e]) != n_tiles * int(tile_words[e]):
            raise GrammarError(
                f"{context} expert {e}: RDNA repacking reads {n_tiles} whole {TILE_ROWS}-row tiles of "
                f"{int(tile_words[e])} words, and the stack holds {int(total_words[e])} words (a CUDA routed "
                "E2M1 stack cuts its last tile, tessera#2694)")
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
                window_bits=wb, rows=rows, cols=cols, arity=2, half=int(getattr(bundle, "half", 16)),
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
            mx = None if mx_all is None else mx_all[e].view(rows, -1)
            units.append(WindowGemvUnit(
                rep=rep, table=table_e, scale=bundle.scale_all if mx is not None else bundle.scale_all[e].contiguous(),
                window_bits=wb, plan=plan, codes_of_state=codes_e, native=native_e,
                family=family, initial_state=init_orig, row_offset=row_offset,
                mx_scale=mx, scale_group_k=None if mx is None else int(bundle.scale_group_k),
            ))
    return units
