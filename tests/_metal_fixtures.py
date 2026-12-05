"""Encoder-built units shared by the Metal planes tests (tessera#2567).  Torch lane.

The roster of families is the contract's: every ``tessera_wire`` format in
``cached_serving_contract()["formats"]``.  Shapes stay small and every encode runs once per
process, so a target stays in seconds.
"""
from __future__ import annotations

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

    ``odd_seed`` gives expert 1's ``up_proj`` a window table of its own.
    """
    q256 = q256 or rung(family, "uniform")
    shapes = {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}
    blobs, weights = [], []
    for e in range(n_experts):
        blobs.append({}), weights.append({})
        for p, (rows, cols) in shapes.items():
            extra = {"window_seed": odd_seed} if odd_seed is not None and (e, p) == (1, "up_proj") else {}
            blobs[e][p], unit_e, forests = encoded(family, rows, cols, q256, 100 * e + len(p), **extra)
            weights[e][p] = reference(unit_e, forests)
    return blobs, weights


def fused_blob(family, names=("gate_proj", "up_proj"), kinds=None):
    blob, _ = fused_blob_with_weights(family, names=names, kinds=kinds)
    return blob


def fused_blob_with_weights(family, names=("gate_proj", "up_proj"), kinds=None):
    """Fused container and each role's reference weights, optionally with per-role rungs."""
    kinds = kinds or ("uniform",) * len(names)
    members, weights = [], {}
    for i, (name, kind) in enumerate(zip(names, kinds)):
        blob, unit_i, forests = encoded(family, 16, 32, rung(family, kind), 7 + i)
        members.append((name, 16, blob))
        weights[name] = reference(unit_i, forests)
    return pack_fused(members), weights
