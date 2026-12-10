"""Shared fixtures for serving nvfp4 moe route tests."""
from __future__ import annotations
import types

import torch

from tessera.compact_prep import parse_compact_wire
from tessera.fused import pack_fused
from tessera.serving.scheme import TESSERA_NVFP4
from window_lut_reference import prepare_reference, window_blob
HIDDEN = INTER = 512
EXPERTS = 2
SHARDS = ("w1", "w3", "w2")
PARTS = ("gate_proj", "up_proj", "down_proj")


def unit_id(expert, shard):
    """The writer's manifest unit_id: the source tensor of the GLOBAL expert's projection."""
    return f"model.mlp.experts.{expert}.{shard}.weight"


def _classes(q256):
    return [{"start": 0, "end": EXPERTS, "q256": {"w13": [q256, q256], "w2": [q256]}}]


def _stack(q256=896):
    wires, units = {}, {}
    for expert in range(EXPERTS):
        for index, (shard, part) in enumerate(zip(SHARDS, PARTS)):
            blob = window_blob(q256, seed=expert * 7 + index, name=unit_id(expert, shard),
                               global_scale=float(2 ** (expert * 3 + index)))
            wires[expert, shard] = pack_fused([(part, 512, blob)])
            units[expert, part] = prepare_reference(parse_compact_wire(blob, device="cpu"))
    declared = {"family": TESSERA_NVFP4, "structure": "routed_moe", "grid": "E2M1x2",
                "body": "WINDOW", "plane": "LUT", "experts": EXPERTS,
                "expert_ids": list(range(EXPERTS)),
                "expert_classes": _classes(q256),
                "groups": {
                    "w13": {"rows": 2 * INTER, "columns": HIDDEN, "q256": q256,
                            "wire_stride": max(len(wires[e, s]) for e in range(EXPERTS)
                                               for s in SHARDS[:2]),
                            "roles": [["gate_proj", INTER], ["up_proj", INTER]]},
                    "w2": {"rows": HIDDEN, "columns": INTER, "q256": q256,
                           "wire_stride": max(len(wires[e, "w2"]) for e in range(EXPERTS)),
                           "roles": [["down_proj", HIDDEN]]}}}
    return wires, declared, units


def _mixed_stack(rungs=(768, 896)):
    """Two storage classes (tessera#2726): storage expert ``s`` is original
    expert ``EXPERTS - 1 - s`` at ``rungs[s]``, so the rung matrices and wires
    are in storage order and ``expert_ids`` is not the identity."""
    wires, blobs = {}, {}
    for storage, q256 in enumerate(rungs):
        for index, (shard, part) in enumerate(zip(SHARDS, PARTS)):
            blob = window_blob(q256, seed=storage * 7 + index,
                               name=unit_id(EXPERTS - 1 - storage, shard),
                               global_scale=float(2 ** (storage * 3 + index)))
            blobs[storage, part] = blob
            wires[storage, shard] = pack_fused([(part, 512, blob)])
    _wires, declared, _units = _stack(rungs[0])
    declared["expert_ids"] = list(reversed(range(EXPERTS)))
    declared["expert_classes"] = [{"start": s, "end": s + 1, "q256": {"w13": [q, q], "w2": [q]}}
                                  for s, q in enumerate(rungs)]
    declared["groups"]["w13"].update(q256=[[q, q] for q in rungs], wire_stride=max(
        len(wires[e, s]) for e in range(EXPERTS) for s in SHARDS[:2]))
    declared["groups"]["w2"].update(q256=[[q] for q in rungs], wire_stride=max(
        len(wires[e, "w2"]) for e in range(EXPERTS)))
    return wires, declared, blobs


def _layer(tp_size=1, tp_rank=0):
    layer = torch.nn.Module()
    layer.moe_config = types.SimpleNamespace(
        is_act_and_mul=True, experts_per_token=2,
        moe_parallel_config=types.SimpleNamespace(
            tp_size=tp_size, tp_rank=tp_rank, ep_size=1, use_ep=False, enable_eplb=False))
    layer.activation = "silu"
    layer.expert_map = None
    layer.global_num_experts = EXPERTS
    layer.apply_router_weight_on_input = False
    layer.swiglu_limit = 10.0
    return layer


def _load_wires(method, layer, wires, omit=None):
    for expert in reversed(range(EXPERTS)):
        for shard in ("w3", "w2", "w1"):
            if (expert, shard) == omit:
                continue
            parameter = layer.w2_wire if shard == "w2" else layer.w13_wire
            parameter.weight_loader(parameter, torch.frombuffer(bytearray(wires[expert, shard]),
                                                                 dtype=torch.uint8),
                                    "wire", shard, expert)
    return method.intake_axes()
