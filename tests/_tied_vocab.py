"""Small LFM vocabulary and a CPU substitute for its device repack kernel."""
import json
from types import SimpleNamespace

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
#: The fused CUDA lane reads at least 128 (BF16, E4M3) or 256 (E2M1) columns.
CUDA_CONFIG = dict(CONFIG, hidden_size=256)
CHOICES = [dict(grid="BF16", q256=1024),
           dict(grid="E4M3", q256=1024, activation_contract="e4m3_per_row_unfloored_t2"),
           dict(grid="E2M1x2", q256=896),
           dict(grid="E4M3", q256=1024, activation_contract="e4m3_per_row_unfloored")]
#: Two adjacent column rates: the CUDA BF16 and E4M3 32-column block descriptors and the E2M1
#: 64-column high-rate masks (6.5 bits per E2M1 tuple at q256 832).
TWO_RUN = [dict(grid="BF16", q256=896), dict(grid="E4M3", q256=896, activation_contract="e4m3_per_row_unfloored"),
           dict(grid="E2M1x2", q256=832)]


def source(path, config=CONFIG):
    shape = config["vocab_size"], config["hidden_size"]
    weight = torch.randn(*shape, generator=torch.Generator().manual_seed(8)).bfloat16()
    save_file({KEY: weight, "model.norm.weight": weight[0].clone()}, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config))
    return weight


def cpu_repack(monkeypatch, platform="gfx1201"):
    """Prepare the platform's owners on CPU: the device repack, the native library builds and the
    admissions that ask a live device are stubbed; every other preparation step runs."""
    from tessera import routed_fused, routed_fused_e2m1
    from tessera.serving import native_ops, rdna_a4_dispatch, rdna_target, rdna_window_dispatch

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
    monkeypatch.setattr("tessera.serving.backend.probed_platform_token", lambda *args, **kwargs: platform)
    rdna = platform.startswith("gfx")
    monkeypatch.setattr(rdna_target, "is_rdna_device", lambda *args: rdna)
    if rdna:
        monkeypatch.setattr(rdna_target, "require_rdna_device", lambda *args: platform)
        monkeypatch.setattr(rdna_a4_dispatch, "_warm_a4_extensions", lambda *args: None)
        monkeypatch.setattr(rdna_window_dispatch, "_warm_window_extensions", lambda *args: None)
    else:
        library = SimpleNamespace(dense_gather=None, dense_gather_fp4=None, dense_gather_mx=None)
        monkeypatch.setattr(routed_fused, "_ext", lambda *args: library)
        monkeypatch.setattr(routed_fused_e2m1, "_ext", lambda *args: library)
        monkeypatch.setattr(routed_fused, "fused_dense_window_supported", lambda *args, **kwargs: None)
        monkeypatch.setattr(native_ops, "require_native_fp4_quant", lambda *args: None)


def fp8_logits(blob, x, terms):
    """Decode wire codes on CPU and apply the row scales after the activation dot.

    An MX plane scales each block by a power of two inside the dot, which is exact."""
    from tessera.decode import unit_scale_field
    from tessera.manifest import ScalePlaneKind
    from tessera.unit_artifact import parse_unit_artifact, reconstruct_unit

    parsed = parse_unit_artifact(blob)
    rows, cols = parsed.unit.body_bits.shape
    weights = reconstruct_unit(parsed.unit, parsed.forests, parsed.code, scale=torch.ones(rows, cols))
    field = unit_scale_field(parsed.unit, rows, cols)
    weights, scales = (weights * field, 1.0) if parsed.unit.scale_plane is ScalePlaneKind.MX else (weights, field[:, 0])
    residual = x.cpu().float()
    dot = torch.zeros(len(x), rows)
    for _ in range(terms):
        scale = residual.abs().amax(dim=1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
        codes = (residual / torch.where(scale == 0, 1., scale)).to(torch.float8_e4m3fn).float()
        dot += (codes @ weights.T) * scale
        residual = residual - codes * scale
    return (dot * scales).bfloat16()
