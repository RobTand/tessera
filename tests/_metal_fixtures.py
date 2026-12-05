"""Encoder-built units shared by the Metal planes tests (tessera#2567).  Torch lane.

The roster of families is the contract's: every ``tessera_wire`` format in
``cached_serving_contract()["formats"]``.  Shapes stay small and every encode runs once per
process, so a target stays in seconds.
"""
from __future__ import annotations

import numpy as np
import torch

from tessera.alphabet import grid_for_name
from tessera.decode import reconstruct_unit
from tessera.export import encode_linear_planes
from tessera.fused_frame import pack_fused
from tessera.manifest import BodyKind, ScalePlaneKind
from tessera.serving.contract import cached_serving_contract

WIRE_FORMATS = {f["family"]: f for f in cached_serving_contract()["formats"] if f["kind"] == "tessera_wire"}
FAMILIES = tuple(WIRE_FORMATS)
#: a rung whose columns all share one rate, one that mixes two, and the contract's widest rate
RUNGS = {
    "TESSERA_BF16_K1": {"uniform": 768, "mixed": 896, "wide": 3584},
    "TESSERA_E4M3_K1": {"uniform": 1536, "mixed": 1408, "wide": 2048},
    "TESSERA_E2M1_K2": {"uniform": 512, "mixed": 448, "wide": 1024},
}
HIDDEN, INTER = 32, 16
_PLANES = {"channel": ScalePlaneKind.CHANNEL, "lut16": ScalePlaneKind.LUT}
_ENCODED: dict = {}


def encoded(family, rows, cols, q256, seed, **kwargs):
    """``(blob, EncodedUnit, forests)`` of a ``rows x cols`` weight on the contract wire of ``family``."""
    key = (family, rows, cols, q256, seed, tuple(sorted(kwargs.items())))
    if key not in _ENCODED:
        wire = WIRE_FORMATS[family]["allowable_rungs"]["wire"]
        recipe = {} if wire["plane"] == "channel" else dict(
            body=BodyKind.WINDOW, scale_plane=_PLANES[wire["plane"]], window_bits=wire["window_bits"])
        torch.manual_seed(seed)
        weight = (torch.randn(rows, cols) * 0.02).contiguous()
        exported, unit, forests = encode_linear_planes(
            weight, grid=grid_for_name(WIRE_FORMATS[family]["grid"]), q256=q256, name="w",
            verify=False, scale_refit=0, **{**recipe, **kwargs})
        _ENCODED[key] = (exported.blob, unit, forests)
    return _ENCODED[key]


def reference(encoded_unit, forests):
    """The reference decoder's weights, float32 ``[rows, cols]``."""
    return reconstruct_unit(encoded_unit, forests, None).float().numpy()


def bits(a):
    """float32 values as their uint32 bits: ``-0.0`` and ``+0.0`` differ."""
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def zero_some_entries(table, grid_name, negative):
    """The table with every fourth state's value ``+0.0`` (or ``-0.0``): a nibble at a time on the pair grid."""
    table = table.copy()
    zero = {"BF16": -(1 << 15), "E4M3": 0x80, "E2M1x2": 0x88}[grid_name] if negative else 0
    table[::4] = zero
    return table


def swiglu(x, weights):
    """Exact float64 SwiGLU chain ``down @ (silu(gate @ x) * (up @ x))``."""
    g = weights["gate_proj"] @ x
    return weights["down_proj"] @ (g / (1 + np.exp(-g)) * (weights["up_proj"] @ x))


def tau_ids(planes):
    """Rows at code row 0, inside the first ``tau`` codes, across the tile boundary and at the end."""
    rate = int(planes.runs[-1, 0])
    tau = -(-planes.window_bits // rate)
    codes = [0, 1, tau - 1, tau, tau + 1, 509, 510, 511, 512, 513, 514, 515, planes.code_rows - 1]
    rows = [c * planes.arity + o for c in codes if 0 <= c < planes.code_rows for o in range(planes.arity)]
    return np.array(sorted(set(rows)), np.int64)


def rung(family, kind):
    return RUNGS[family][kind]


def shape(family, kind):
    """``(rows, cols)``: compact, or past one 512-code tile for ``multitile``."""
    arity = WIRE_FORMATS[family]["allowable_rungs"]["code_arity"]
    return {"compact": (16, 512), "multitile": (544 * arity, 16)}[kind]


def unit(family, kind="uniform", size="compact", seed=1, **kwargs):
    rows, cols = shape(family, size)
    return encoded(family, rows, cols, rung(family, kind), seed, **kwargs)


def routed_experts(family, n_experts=4, hidden=HIDDEN, inter=INTER, q256=None, odd_seed=None):
    """``[{"gate_proj": blob, ...}]`` and each unit's reference weights, per expert.

    ``q256(expert, projection)`` is each unit's rung (default: the family's uniform rung).
    ``odd_seed`` gives expert 1's ``up_proj`` a window table of its own.
    """
    q256 = q256 or (lambda e, p: rung(family, "uniform"))
    shapes = {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}
    blobs, weights = [], []
    for e in range(n_experts):
        blobs.append({}), weights.append({})
        for p, (rows, cols) in shapes.items():
            extra = {"window_seed": odd_seed} if odd_seed is not None and (e, p) == (1, "up_proj") else {}
            blobs[e][p], unit_e, forests = encoded(family, rows, cols, q256(e, p), 100 * e + len(p), **extra)
            weights[e][p] = reference(unit_e, forests)
    return blobs, weights


def fused_blob(family, names=("gate_proj", "up_proj"), kinds=None):
    blob, _ = fused_blob_with_weights(family, names=names, kinds=kinds)
    return blob


def fused_blob_with_weights(family, names=("gate_proj", "up_proj"), kinds=None):
    """Fused container and each role's reference weights, optionally with per-role rungs."""
    kinds = kinds or ("uniform",) * len(names)
    return fused_module(family, [(name, 16, rung(family, kind)) for name, kind in zip(names, kinds)])


def fused_module(family, roles, cols=32):
    """Fused container of ``roles`` ``[(name, rows, q256)]`` and each role's reference weights."""
    members, weights = [], {}
    for i, (name, rows, q256) in enumerate(roles):
        blob, unit_i, forests = encoded(family, rows, cols, q256, 7 + i)
        members.append((name, rows, blob))
        weights[name] = reference(unit_i, forests)
    return pack_fused(members), weights
