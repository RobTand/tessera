"""``--shared-candidate-pricing`` is refused before the export writes anything (#2243)."""
import json
import sys

import pytest
import torch
from safetensors.torch import save_file

from tessera import export_serving

KEY = "model.embed_tokens.weight"
PLANS = {"no-nvfp4": "PASSTHROUGH", "nvfp4": {"grid": "E2M1x2", "q256": 896}}


def run_export(path, monkeypatch, plan, *options):
    src, out = path / "source", path / "out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(dict(
        architectures=["Qwen3ForCausalLM"], hidden_size=64, vocab_size=96, tie_word_embeddings=False)))
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(1337)).bfloat16()
    save_file({KEY: weight, "lm_head.weight": weight.flip([0])}, src / "model.safetensors")
    (path / "plan.json").write_text(json.dumps({KEY: plan}))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--plan-json", str(path / "plan.json"),
                                      "--layers", "0", "--device", "cpu", "--fit-tp-size", "2", *options])
    export_serving.main()
    return out


@pytest.mark.parametrize("plan", PLANS.values(), ids=PLANS)
def test_refuses_before_writing(tmp_path, monkeypatch, plan):
    with pytest.raises(SystemExit, match="--shared-candidate-pricing"):
        run_export(tmp_path, monkeypatch, plan, "--shared-candidate-pricing")
    assert not (tmp_path / "out").exists()


def test_same_export_without_the_option_writes(tmp_path, monkeypatch):
    out = run_export(tmp_path, monkeypatch, PLANS["no-nvfp4"])
    assert "shared_candidate_resident_pricing" not in json.loads((out / "tessera_serving_manifest.json").read_text())
