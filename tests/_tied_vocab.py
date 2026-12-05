"""Small LFM vocabulary and a CPU substitute for its device repack kernel."""
import json

import torch
from safetensors.torch import save_file

from tessera import compact_prep
from tessera.planes import PlaneKind
from window_pack_reference import pack_bitstream

OWNER = "model.embed_tokens"
KEY = OWNER + ".weight"
WIRE = OWNER + ".wire_bytes"
SCALE = OWNER + ".trellis_input_global_scale"
CONFIG = dict(architectures=["Lfm2MoeForCausalLM"], tie_word_embeddings=True,
              hidden_size=64, vocab_size=128)
CHOICES = [dict(grid="BF16", q256=1024),
           dict(grid="E4M3", q256=1024, activation_contract="e4m3_per_row_unfloored_t2"),
           dict(grid="E2M1x2", q256=896),
           dict(grid="E4M3", q256=1024, activation_contract="e4m3_per_row_unfloored")]


def source(path):
    weight = torch.randn(128, 64, generator=torch.Generator().manual_seed(8)).bfloat16()
    save_file({KEY: weight, "model.norm.weight": weight[0].clone()}, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(CONFIG))
    return weight


def cpu_repack(monkeypatch):
    from tessera.serving import rdna_a4_dispatch, rdna_target, rdna_window_dispatch

    def repack(meta, rows, cols, device, scratch=None, **kwargs):
        rate_bits = "".join(f"{b:08b}" for b in meta.chunks[PlaneKind.BODY])
        n = meta.rows // meta.grid.arity
        start, stop = (r // meta.grid.arity for r in rows)
        data, bit = [], 0
        for rate in meta.rates:
            data.append([int(rate_bits[bit+i*rate:bit+(i+1)*rate], 2) for i in range(start, stop)])
            bit += n * rate
        return pack_bitstream(torch.tensor(data).T, meta.rates)

    monkeypatch.setattr(compact_prep, "_repack_window_compact", repack)
    monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *args: "gfx1201")
    monkeypatch.setattr(rdna_a4_dispatch, "_warm_a4_extensions", lambda *args: None)
    monkeypatch.setattr(rdna_window_dispatch, "_warm_window_extensions", lambda *args: None)
