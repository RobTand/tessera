"""Shared fixtures for serving nvfp4 moe route tests."""
from __future__ import annotations
from tessera.compact_prep import parse_compact_wire
from tessera.fused import pack_fused
from tessera.serving.scheme import TESSERA_NVFP4
from window_lut_reference import prepare_reference, window_blob
HIDDEN = INTER = 512
EXPERTS = 2
SHARDS = ("w1", "w3", "w2")
PARTS = ("gate_proj", "up_proj", "down_proj")


def _classes(q256):
    return [{"start": 0, "end": EXPERTS, "q256": {"w13": [q256, q256], "w2": [q256]}}]


def _stack(q256=896):
    wires, units = {}, {}
    for expert in range(EXPERTS):
        for index, (shard, part) in enumerate(zip(SHARDS, PARTS)):
            blob = window_blob(q256, seed=expert * 7 + index, name=part,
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
