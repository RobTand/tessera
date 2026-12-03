"""Regress the historical FP4 quantizer receipt against a real runtime.

The archive preserves measured outputs from the old T4 serving images.
These checks do not create a current WINDOW serving attestation.
The tests skip at import where vLLM is absent. A skip is not a pass.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="the serve runtime's own torch")
pytest.importorskip("vllm", reason="the fp4 activation quantizer is vLLM's operator")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from tessera.serving.activation_attestation import PROBES

CHECKOUT = Path(__file__).resolve().parents[1]
ARCHIVE = CHECKOUT / "experiments" / "results" / "t4_activation_quantizers_historical_20261007.json"


@pytest.fixture(scope="module")
def emitted():
    if not torch.cuda.is_available():
        pytest.fail("the serve image is present but this process has no CUDA device; "
                    "a table cannot be attested against a runtime that did not run")
    from static_nvfp4_attestation import _run_probes
    return {row["id"]: row for row in _run_probes(PROBES)}


def test_the_runtime_still_emits_every_published_vector(emitted):
    import json
    published = json.loads(ARCHIVE.read_text())
    entries = published["platforms"]["sm_121"]
    assert isinstance(entries, list) and entries, (
        "sm_121 must publish one attestation per image, not a bare table")
    matched = [entry["generated"]["image"] for entry in entries
               if all(emitted[row["id"]] == row
                      for row in entry["contracts"]["e2m1_group16_ue4m3_static"]["vectors"])]
    assert matched, (
        "this runtime reproduces none of the packaged sm_121 attestations; "
        f"regenerate the table with {published['generator']}, "
        "and do not widen a consumer's tolerance to absorb the difference")


def test_the_generated_table_passes_the_packaged_grammar(emitted):
    """The measured operator output must satisfy the historical grammar."""
    from tessera.serving.activation_attestation import validate_activation_quantizers
    from tessera.serving.contract import require_runtime_image
    import json

    block = json.loads(ARCHIVE.read_text())
    fresh = json.loads(json.dumps(block))
    first = fresh["platforms"]["sm_121"][0]
    first["contracts"]["e2m1_group16_ue4m3_static"]["vectors"] = [
        emitted[row["id"]] for row in
        block["platforms"]["sm_121"][0]["contracts"]["e2m1_group16_ue4m3_static"]["vectors"]]
    platforms = ["sm_121"]
    served = {"sm_121": {"e2m1_group16_ue4m3_static"}}
    validate_activation_quantizers(fresh, platforms=platforms,
                                   cell_contracts=served,
                                   require_image=require_runtime_image)


def test_the_runtime_matches_vllm_sm121_nan_probes():
    """Confirm pinned vLLM scaled_fp4_quant reproduces the shared NaN/Inf contract."""
    import struct
    from _nvfp4_nan_probes import VLLM_SM121_NAN_PROBES, bf16_hex_to_fp16_bits
    from static_nvfp4_attestation import ROW_TILE, _decode
    from tessera.serving import native_ops

    if not torch.cuda.is_available():
        pytest.fail("the serve image is present but this process has no CUDA device")
    native_ops._load_native_ops("nvfp4 nan parity probe")
    assert native_ops.has_fp4_quant()

    for scale_hex in sorted({v["global_scale"] for v in VLLM_SM121_NAN_PROBES}):
        rows = [v for v in VLLM_SM121_NAN_PROBES if v["global_scale"] == scale_hex]
        g_val = struct.unpack(">f", bytes.fromhex(scale_hex[2:]))[0]
        g = torch.tensor([g_val], dtype=torch.float32, device="cuda")
        for dtype, encode in (
            (torch.bfloat16, lambda items: [int(tok, 16) for tok in items]),
            (torch.float16, lambda items: [bf16_hex_to_fp16_bits(tok) for tok in items]),
        ):
            raw = [encode(v["input"]) for v in rows]
            padded = raw + [raw[0]] * (-len(raw) % ROW_TILE)
            x = torch.tensor(padded, dtype=torch.uint16, device="cuda").view(dtype).contiguous()
            packed, blocked = native_ops.native_fp4_quant(x, g)
            codes, stored = _decode(packed, blocked, x.shape[0], x.shape[1])
            for idx, v in enumerate(rows):
                assert stored[idx] == [v["stored_scale"]], (v["id"], dtype)
                assert codes[idx] == v["codes"], (v["id"], dtype)
