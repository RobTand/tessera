"""Shared fixtures for step4 route qualification tests."""
from __future__ import annotations
from experiments.step4_route_qualification import DENSE_LAUNCHES


def entry(family, *, symbol=None, decoder=None, launches=1, modules=1, shape="M512:N6144:K1024",
          names=None, unnamed=0, mode="resident"):
    # Use one admitted launch. A test can select another launch explicitly.
    contract, pairs = DENSE_LAUNCHES[family]
    native_symbol, native_decoder = pairs[0]
    record = {"policy": f"{family}:{mode}", "shape": shape,
              "symbol": native_symbol if symbol is None else symbol,
              "decoder": native_decoder if decoder is None else decoder,
              "contract": contract, "kind": "dense", "launches": launches, "modules": modules}
    if names is not None:
        record["module_names"] = list(names)
        record["unnamed_modules"] = unnamed
        record["dispatches_without_prefix"] = 0
    return record


def trace(*entries, identity=False):
    payload = {"schema": "tessera.route_trace/1", "entries": list(entries)}
    if identity:
        payload.update(identity_version=1, rank=0, world_size=1, rank_source="torch.distributed",
                       rank_conflict=None, platform="sm_121")
    return payload
