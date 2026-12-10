"""Two-arm gate for routing-weighted per-expert MoE Hessians (tessera#2910).

Arm A quantizes every routed expert's gate/up against the layer's shared
Hessian.  Arm B quantizes expert ``e`` against ``H_e = (1-eps) H_routed_e +
eps H_shared`` (``moe_hessian_streaming``).  Both arms run the real LDLQ
encoder (``export.encode_linears_planes``) at the same rung, so every unit has
the same exact byte count by construction; the harness checks that and fails
if the bytes differ.

The score is **held-out**: tokens the Hessians never saw, routed by the layer's
own router.  Three numbers per arm and rung:

* ``gate_up_err`` -- ``sum_t sum_e p_te ||(W-Wq) x_t||^2 / sum_t sum_e p_te
  ||W x_t||^2`` over gate and up: the routing-weighted output error each
  expert is served;
* ``layer_err`` -- ``||y - yq||^2 / ||y||^2`` for the layer output
  ``y = sum_e p_te down_e(silu(gate_e x) * up_e x)`` (down kept unquantized);
* ``kl`` -- mean ``KL(softmax(U y) || softmax(U yq))`` through a fixed random
  readout ``U``: a logit-delta proxy for served KL, **not** served KL.

The result is a screen (AGENTS rule 7): synthetic or small-MoE evidence for
whether a served-KL measurement against a BF16 teacher is worth taking.  The
down projection is not quantized in either arm.

``LayerData`` is the seam to a real model: its weights and a replayable
calibration and held-out source are all the gate reads.
"""
from __future__ import annotations

import argparse
import builtins
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
import os
import resource
import sys
import time

import torch

from .alphabet import E2M1_GRID
from .compensate import block_ldl, regularize_hessian
from .decode import reconstruct_unit
from .errors import GrammarError
from .export import DEFAULT_CODE, DEFAULT_LDLQ_BLOCK, DEFAULT_LDLQ_SIGMA, encode_linears_planes
from .moe_hessian_streaming import DEFAULT_EPS, convex_eps, stream_layers

SCHEMA = "tessera.moe_hessian_ab.v1"
#: Rungs of the arity-1 E2M1 grid that land at 2.02 / 2.52 / 2.76 bpp.
DEFAULT_RUNGS = (320, 448, 512)
Batches = Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor]]]


@dataclass(frozen=True)
class LayerData:
    """One MoE layer: weights, and replayable calibration / held-out inputs."""

    name: str
    gate: torch.Tensor      #: [E, inter, d]
    up: torch.Tensor        #: [E, inter, d]
    down: torch.Tensor      #: [E, d, inter]
    calibration: Batches    #: yields (x [n, d], routing_weights [n, E])
    heldout: Batches
    readout: torch.Tensor   #: [V, d]


# --------------------------------------------------------------------------
# A small synthetic MoE whose experts specialise on distinct input subspaces.
# --------------------------------------------------------------------------

def synthetic_layer(name, *, seed, experts=8, width=256, inter=64, rank=24, topk=2,
                    calib_tokens=4096, heldout_tokens=4096, batch=1024, noise=0.05,
                    sharpness=4.0, vocab=512, routing="specialized") -> LayerData:
    """``routing``: ``specialized`` (each expert owns a subspace and the router
    finds it), ``uniform`` (every expert weighs every token equally -- the arms
    must tie) or ``isotropic`` (isotropic tokens, routing independent of them)."""
    if routing not in ("specialized", "uniform", "isotropic"):
        raise GrammarError(f"routing must be specialized, uniform or isotropic, got {routing!r}")
    if experts * rank > width:
        raise GrammarError(f"{experts} experts of rank {rank} do not fit in width {width}")
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(width, experts * rank, generator=g))[0]
    basis = basis.T.reshape(experts, rank, width)          # [E, rank, d], orthonormal rows

    def gaussian(*shape, scale):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().float()

    gate, up = gaussian(experts, inter, width, scale=width ** -0.5), gaussian(experts, inter, width, scale=width ** -0.5)
    down = gaussian(experts, width, inter, scale=inter ** -0.5)
    readout = gaussian(vocab, width, scale=width ** -0.5)

    def sample(count, stream_seed):
        s = torch.Generator().manual_seed(stream_seed)
        owner = torch.randint(experts, (count,), generator=s)
        z = torch.randn(count, rank, generator=s)
        if routing == "isotropic":
            x = torch.randn(count, width, generator=s)
            logit = torch.randn(count, experts, generator=s)
        else:
            x = torch.einsum("tr,trd->td", z, basis[owner]) + noise * torch.randn(count, width, generator=s)
            logit = (torch.einsum("erd,td->ter", basis, x) ** 2).sum(-1) / rank
        top = torch.topk(logit, topk, dim=1)
        p = torch.zeros(count, experts)
        p.scatter_(1, top.indices, torch.softmax(sharpness * top.values, dim=1))
        if routing == "uniform":
            p = torch.full((count, experts), 1.0 / experts)
        return x, p

    def source(count, stream_seed):
        x, p = sample(count, stream_seed)
        return lambda: ((x[i:i + batch], p[i:i + batch]) for i in range(0, count, batch))

    return LayerData(name, gate, up, down, source(calib_tokens, seed * 2 + 1),
                     source(heldout_tokens, seed * 2 + 2), readout)


# --------------------------------------------------------------------------
# Quantize one arm, score it.
# --------------------------------------------------------------------------

def _quantize(layer: LayerData, factors, *, q256, block, scale_refit):
    """gate/up of every expert against its own LDL factor.  Returns (gate_q, up_q, bytes)."""
    experts = layer.gate.shape[0]
    weights = [layer.gate[e].bfloat16() for e in range(experts)] + \
              [layer.up[e].bfloat16() for e in range(experts)]
    encoded = encode_linears_planes(
        weights, grid=E2M1_GRID, q256=q256, verify=False, scale_refit=scale_refit,
        ldl=list(factors) * 2, ldl_block=block)
    recon = torch.stack([reconstruct_unit(unit, forests, DEFAULT_CODE).float()
                         for _, unit, forests in encoded])
    nbytes = [exported.exact_bytes for exported, _, _ in encoded]
    bpp = float(encoded[0][0].bpp)
    return recon[:experts], recon[experts:], nbytes, bpp


def _silu(v):
    return v * torch.sigmoid(v)


def _score(layer: LayerData, gate_q, up_q, temperature=None):
    """Held-out gate/up output error, layer-output error and the KL proxy."""
    num = den = out_num = out_den = kl = 0.0
    rows = 0
    logits_ref = []
    for x, p in layer.heldout():
        x, p = x.double(), p.double()
        y = torch.zeros_like(x)
        yq = torch.zeros_like(x)
        for e in range(p.shape[1]):
            hit = torch.nonzero(p[:, e] > 0).flatten()
            if hit.numel() == 0:
                continue
            xe, w = x[hit], p[hit, e:e + 1]
            g, u = xe @ layer.gate[e].double().T, xe @ layer.up[e].double().T
            gq, uq = xe @ gate_q[e].double().T, xe @ up_q[e].double().T
            num += float((w * ((g - gq) ** 2).sum(1, keepdim=True)).sum() +
                         (w * ((u - uq) ** 2).sum(1, keepdim=True)).sum())
            den += float((w * (g ** 2).sum(1, keepdim=True)).sum() +
                         (w * (u ** 2).sum(1, keepdim=True)).sum())
            y[hit] += w * (_silu(g) * u) @ layer.down[e].double().T
            yq[hit] += w * (_silu(gq) * uq) @ layer.down[e].double().T
        out_num += float(((y - yq) ** 2).sum())
        out_den += float((y ** 2).sum())
        ref, got = y @ layer.readout.double().T, yq @ layer.readout.double().T
        if temperature is None:
            logits_ref.append(ref)
        else:
            ref, got = ref * temperature, got * temperature
            kl += float((torch.softmax(ref, 1) *
                         (torch.log_softmax(ref, 1) - torch.log_softmax(got, 1))).sum())
        rows += x.shape[0]
    if temperature is None:
        return torch.cat(logits_ref).std().item()
    return {"gate_up_err": num / den, "layer_err": out_num / out_den, "kl": kl / rows}


def _logit_temperature(layer: LayerData, target_std=2.0):
    """One scalar from the reference alone, so both arms read the same softmax."""
    zero = torch.zeros_like(layer.gate)
    return target_std / _score(layer, zero, zero, temperature=None)


@contextmanager
def disk_write_guard():
    """Record every write-mode ``open`` / ``os.open`` / ``torch.save`` inside it.

    It replaces ``builtins.open``, ``io.open``, ``os.open`` and ``torch.save``
    process-wide while it runs and restores them on exit, so a write by any
    thread in that window is recorded.  It is not a proof about other
    processes or about native writers: it covers this process's Python entry
    points.  ``getrusage`` block counts ride beside it in the receipt.
    """
    attempts = []
    real = {"open": builtins.open, "os": os.open, "save": torch.save}

    def opened(file, mode="r", *a, **k):
        if set(str(mode)) & set("wax+"):
            attempts.append(("open", str(file), str(mode)))
        return real["open"](file, mode, *a, **k)

    def os_opened(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            attempts.append(("os.open", str(path), flags))
        return real["os"](path, flags, *a, **k)

    def saved(obj, f, *a, **k):
        attempts.append(("torch.save", str(f), None))
        return real["save"](obj, f, *a, **k)

    builtins.open, io.open, os.open, torch.save = opened, opened, os_opened, saved
    try:
        yield attempts
    finally:
        builtins.open, io.open, os.open, torch.save = real["open"], real["open"], real["os"], real["save"]


def _factors(layer: LayerData, eps, block, budget_bytes):
    """Stream the layer; each expert's H becomes its LDL factor at once."""
    width = layer.gate.shape[2]
    out = {}

    def sink(_, expert, H):
        out[expert] = block_ldl(regularize_hessian(H, sigma_reg=DEFAULT_LDLQ_SIGMA), block)

    with disk_write_guard() as attempts:
        receipts = stream_layers([(layer.name, layer.calibration)], width=width,
                                 experts=layer.gate.shape[0], sink=sink, eps=eps,
                                 budget_bytes=budget_bytes)
    receipt = receipts[layer.name]
    return [out[e] for e in range(layer.gate.shape[0])], receipt, attempts


def run_layer(layer: LayerData, *, eps=DEFAULT_EPS, rungs=DEFAULT_RUNGS,
              block=DEFAULT_LDLQ_BLOCK, scale_refit=4, budget_bytes=None) -> dict:
    """A against B on one layer at every rung; bytes are checked equal."""
    temperature = _logit_temperature(layer)
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    factors = {"A": None, "B": None}
    streams = {}
    for arm, arm_eps in (("A", 1.0), ("B", eps)):
        factors[arm], receipt, attempts = _factors(layer, arm_eps, block, budget_bytes)
        streams[arm] = {**receipt.__dict__, "disk_write_attempts": len(attempts)}
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    rows = []
    for q256 in rungs:
        row = {"q256": q256}
        for arm in ("A", "B"):
            gate_q, up_q, nbytes, bpp = _quantize(
                layer, factors[arm], q256=q256, block=block, scale_refit=scale_refit)
            row[arm] = _score(layer, gate_q, up_q, temperature)
            row[arm]["bytes"] = sum(nbytes)
            row["bpp"] = bpp
        if row["A"]["bytes"] != row["B"]["bytes"]:
            raise GrammarError(f"{layer.name} q256 {q256}: arm bytes differ "
                               f"({row['A']['bytes']} vs {row['B']['bytes']}); not a matched-byte A/B")
        row["B_over_A"] = {k: row["B"][k] / row["A"][k] for k in ("gate_up_err", "layer_err", "kl")}
        rows.append(row)
    return {"layer": layer.name, "eps": eps, "rungs": rows, "stream": streams,
            "ru_oublock_delta": ru1.ru_oublock - ru0.ru_oublock, "ru_maxrss": ru1.ru_maxrss}


def run_ab(layers: Iterable[LayerData], **kwargs) -> dict:
    """The gate: every layer, every rung.  ``B_wins`` needs B strictly below A on
    ``gate_up_err`` and ``kl`` at every rung of every layer."""
    reports = [run_layer(layer, **kwargs) for layer in layers]
    wins = all(r["B_over_A"][k] < 1.0 for rep in reports for r in rep["rungs"]
               for k in ("gate_up_err", "kl"))
    return {"schema": SCHEMA, "label": "screen: held-out layer error and a logit-KL proxy; "
            "not served KL against a BF16 teacher", "layers": reports, "B_wins": wins}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--inter", type=int, default=64)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--heldout-tokens", type=int, default=4096)
    ap.add_argument("--routing", default="specialized")
    ap.add_argument("--eps", type=float, default=None, help="blend fraction (default 0.01)")
    ap.add_argument("--token-eps", type=float, default=None,
                    help="ExLlamaV3 --moe_affinity_eps; converted with convex_eps")
    ap.add_argument("--rungs", default=",".join(map(str, DEFAULT_RUNGS)))
    ap.add_argument("--budget-bytes", type=int, default=None)
    ap.add_argument("--scale-refit", type=int, default=4)
    ap.add_argument("--out", required=True, help="JSON verdict file")
    args = ap.parse_args(argv)
    if args.eps is not None and args.token_eps is not None:
        raise GrammarError("pass --eps or --token-eps, not both")
    eps = DEFAULT_EPS if args.eps is None and args.token_eps is None else (
        args.eps if args.eps is not None else convex_eps(args.token_eps))
    layers = (synthetic_layer(
        f"synthetic-{args.routing}-{i}", seed=args.seed + i, experts=args.experts,
        width=args.width, inter=args.inter, rank=args.rank, topk=args.topk,
        calib_tokens=args.calib_tokens, heldout_tokens=args.heldout_tokens,
        routing=args.routing) for i in range(args.layers))
    started = time.time()
    report = run_ab(layers, eps=eps, rungs=tuple(int(r) for r in args.rungs.split(",")),
                    budget_bytes=args.budget_bytes, scale_refit=args.scale_refit)
    report["seconds"] = round(time.time() - started, 1)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({"B_wins": report["B_wins"], "out": args.out}))
    return 0 if report["B_wins"] or args.routing != "specialized" else 1


if __name__ == "__main__":
    sys.exit(main())
