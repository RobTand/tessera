"""Encode real expert output-row tiles and score four activation contracts."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from formats import FP8, activation, land_scale, npk_bytes, rotate, weight_scale
from tessera.alphabet import E4M3_GRID
from tessera.encode import viterbi_window, window_table
from tessera.scale_channel import default_channel_sigma

MODEL = Path("/mnt/shared/models/GLM-5.3-Flash-BF16")
CAPTURE = Path("/mnt/shared/dq-runs/glm53-bf16-pread-capture-1469b9b-20260901/act")
PROJECTIONS = [(5, "gate_proj"), (20, "up_proj"), (42, "gate_proj"), (42, "down_proj")]
CONTRACTS = ("A16", "MX-A8", "T-A8", "T-A8-2term")
OUT = Path(os.environ["OUT"])


def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def weight(index, layer, proj):
    key = f"model.language_model.layers.{layer}.mlp.experts.0.{proj}.weight"
    with safe_open(MODEL / index[key], framework="pt") as f:
        t = f.get_tensor(key)
    assert t.dtype == torch.bfloat16
    return t.cuda().float(), index[key]


def encoded(w, book, rate, plane, sigma, passes):
    L = int(math.log2(book.numel()))
    values = book.view(FP8).float()
    stored, scale = weight_scale(w, plane, sigma, values.abs().max())
    group = w.size(1) if plane == "channel" else 32
    for _ in range(passes):
        metric = (scale / scale.amax(dim=0)).square().expand_as(w).contiguous()
        states, _ = viterbi_window(w / scale, values[:, None], L, rate, weights=metric,
                                   impl="fused", want_sse=False)
        q = values[states]
        # Land the least-squares scale on the plane after each exact path search.
        qg, wg = q.reshape(*stored.shape, group), w.reshape(*stored.shape, group)
        denom = qg.square().sum(-1)
        previous = scale.expand_as(w)[:, ::group]
        fit = torch.where(denom > 0, (qg * wg).sum(-1) / denom.clamp_min(1e-30), previous)
        new_stored, new_scale = land_scale(torch.where(fit > 0, fit, previous), plane)
        if torch.equal(new_stored, stored):
            break
        stored, scale = new_stored, new_scale

    # Serialize the selected branch symbols and reconstruct the state windows from bytes.
    # The production fused recurrence starts at zero in every column.
    symbols = (states.cpu().numpy() & ((1<<rate)-1)).astype(np.uint8)
    shifts = np.arange(rate-1, -1, -1)
    body = np.packbits((symbols[...,None] >> shifts) & 1)
    read = (np.unpackbits(body).reshape(*symbols.shape,rate) << shifts).sum(-1)
    state = np.zeros(w.size(1), dtype=np.int64)
    decoded = np.empty_like(read)
    for row, update in enumerate(read):
        state = ((state << rate) | update) & ((1 << L)-1)
        decoded[row] = state
    restored = torch.from_numpy(decoded).to(w.device)
    assert torch.equal(restored, states)
    return values[restored] * scale, stored, dict(body=body.nbytes, scale=stored.nbytes,
        table=book.nbytes if L == 14 else 0), hashlib.sha256(body.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--row-tile", action="store_true", help="128-row sensitivity study with five scale fits")
    tile = parser.parse_args().row_tile
    passes = 5 if tile else 2
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    index = json.loads((MODEL/"model.safetensors.index.json").read_text())["weight_map"]
    limit = json.loads((MODEL/"config.json").read_text())["text_config"]["swiglu_limit"]
    sigma = default_channel_sigma(E4M3_GRID)
    lut = window_table(E4M3_GRID, 14, sigma=sigma).cuda()
    npk = npk_bytes().cuda()
    raw = dict(scope="first 128 rows" if tile else "full TP2 rank 0", max_passes=passes, inputs=[], scores=[], lut_sigma=sigma, lut_sha=digest(lut), npk_sha=digest(npk))
    for layer, proj in PROJECTIONS:
        capture_file = CAPTURE/f"model__language_model__layers__{layer}__mlp__experts.pt"
        captured = torch.load(capture_file, map_location="cpu", weights_only=True)["inputs"]
        x = captured[-1024:].cuda().bfloat16().float()
        full, shard = weight(index, layer, proj)
        meta = dict(layer=layer, projection=proj, expert=0, source_shape=list(full.shape),
                    source_sha256=digest(full.bfloat16()), shard=shard, capture=str(capture_file),
                    captured_shape=list(captured.shape), captured_slice=[len(captured)-len(x),len(captured)],
                    captured_sha256=digest(x.bfloat16()))
        if proj == "down_proj":
            gate, _ = weight(index, layer, "gate_proj")
            up, _ = weight(index, layer, "up_proj")
            gate = (x @ gate.T).bfloat16().float().clamp(max=limit)
            up = (x @ up.T).bfloat16().float().clamp(-limit,limit)
            x = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        if tile:
            w = full[:128].contiguous()
        elif proj == "down_proj":
            w = full[:, :full.shape[1]//2].contiguous()
            x = x[:, :w.shape[1]].contiguous()
        else:
            w = full[:full.shape[0]//2].contiguous()
        y = x @ w.T
        meta.update(scored_shape=list(w.shape), x_sha=digest(x.bfloat16()), x_norm=x.norm().item())
        raw["inputs"].append(meta)
        gen = torch.Generator().manual_seed(1731+layer)
        signs = (torch.randint(2,(w.size(1),), generator=gen)*2-1).float().cuda()
        packed_signs = np.packbits((signs.cpu().numpy() > 0))
        for block in (0,128,512):
            wr = rotate(w,block,signs) if block else w
            xr = (rotate(x,block,signs) if block else x).bfloat16().float()
            acts = {c:activation(xr,c) for c in CONTRACTS}
            for book, plane, arm, spread in (
                (lut,"channel","tessera_lut14_channel",sigma),
                (npk,"channel","npk16_channel",float(npk.view(FP8).float().square().mean().sqrt())),
                (npk,"mx","npk16_mxfp8",float(npk.view(FP8).float().square().mean().sqrt())),
            ):
                if block == 0 and book is npk:
                    continue
                arm += "_had" if block else "_norot"
                for rate in (2,3,4):
                    start = time.monotonic()
                    hat, scale_bytes, sizes, body_sha = encoded(wr,book,rate,plane,spread,passes)
                    sizes["sign"] = packed_signs.nbytes if block else 0
                    errors = {c:float((a @ hat.T - y).norm()/y.norm()) for c,a in acts.items()}
                    # All columns retain the full state history after eight rows even at R2/L16.
                    steady = {c:float((a @ hat[8:].T-y[:,8:]).norm()/y[:,8:].norm()) for c,a in acts.items()}
                    row = dict(layer=layer, projection=proj, R=rate, block=block, arm=arm,
                        plane_bytes=sizes, bpp=8*sum(sizes.values())/w.numel(), scores=errors,
                        after_row8=steady, weight_rel=float((hat-wr).norm()/wr.norm()),
                        body_sha=body_sha, scale_sha=digest(scale_bytes), seconds=time.monotonic()-start)
                    assert all(math.isfinite(v) for v in errors.values())
                    raw["scores"].append(row)
                    (OUT/"frontier.json").write_text(json.dumps(raw,indent=1))
                    print(layer,proj,arm,block,rate,round(errors["A16"],5),round(row["seconds"],2),flush=True)


if __name__ == "__main__":
    main()
