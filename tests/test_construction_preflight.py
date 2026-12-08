"""The portable census preflight reports real config shapes, not module offers."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import subprocess

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import tessera_construction_census as census

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/results/glm53_u1_stub_d_config.json"


@pytest.fixture
def config_dir(tmp_path):
    value = json.loads(CONFIG.read_text())
    (tmp_path / "config.json").write_text(json.dumps(value))
    return tmp_path


def test_preflight_keeps_global_and_local_kda_roles(config_dir):
    receipt = config_dir / "preflight.json"
    subprocess.run(
        [sys.executable, str(ROOT / "tools/tessera_construction_census.py"),
         str(config_dir), str(receipt), "--dry-run",
         "--runtime-image", "declared-image"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    result = json.loads(receipt.read_text())
    assert result["construction_performed"] is False
    assert result["status"] == "preflight-only"
    assert result["model_construction_performed"] is False
    assert result["cpu_linear_construction_performed"] is False
    assert result["cuda_initialized"] is False
    assert "linears" not in result
    one, two = result["KDA_geometry"]
    assert one["columns"] == two["columns"] == 4096
    assert one["global_rows"] == two["global_rows"] == 24896
    assert one["local_rows"] == 24896
    assert two["local_rows"] == 12576
    assert two["local_output_sizes"] == [4096, 4096, 4096, 32, 128, 128]
    assert two["replicated_shard_ids"] == [4, 5]
    assert result["text_dimensions"]["index_n_heads"] == 32
    assert result["config"]["bytes"] == (config_dir / "config.json").stat().st_size


@pytest.mark.parametrize("defect", ["layer_count", "hidden_size", "head_count", "head_dim"])
def test_preflight_refuses_shapes_that_a_device_load_cannot_use(config_dir, defect):
    path = config_dir / "config.json"
    value = json.loads(path.read_text())
    text = value["text_config"]
    if defect == "layer_count":
        text["num_hidden_layers"] += 1
    elif defect == "hidden_size":
        text["hidden_size"] = 0
    elif defect == "head_count":
        text["linear_attn_config"]["num_heads"] = 63
    else:
        text["linear_attn_config"]["head_dim"] = 0
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="layer count|hidden size|head count|head dimension"):
        census.preflight(str(config_dir), "declared-image")


def test_input_width_variants_do_not_hide_offers_but_missing_offers_do(monkeypatch):
    from types import ModuleType, SimpleNamespace
    from tessera.serving.contract import classify_construction, construction_entry_from_receipt

    class Linear:
        def __init__(self, columns, prefix, offered):
            self.prefix = prefix
            self.input_size, self.output_size = columns, 2
            self.quant_method = SimpleNamespace()
            self.quant_config = object() if offered else None
            self.weight = SimpleNamespace(shape=(2, columns), dtype="metadata-only")

        def named_parameters(self, recurse=False):
            return [("weight", self.weight)]

    class Model(list):
        def named_modules(self):
            return [(str(index), layer) for index, layer in enumerate(self)]

    module = ModuleType("vllm.model_executor.layers.linear")
    module.LinearBase = Linear
    monkeypatch.setitem(sys.modules, module.__name__, module)
    baseline = json.loads((ROOT / "docs/measurements/construction/qwen3-0.6b.json").read_text())
    for second_offered in (True, False):
        model = Model([
            Linear(4, "model.layers.0.self_attn.o_proj", True),
            Linear(8, "model.layers.1.self_attn.o_proj", second_offered)])
        calls = [(layer.prefix, layer) for layer in model if layer.quant_config is not None]
        rows = census.census(model, SimpleNamespace(calls=calls))
        entry = construction_entry_from_receipt({**baseline, **rows})
        expected = "offered" if second_offered else "disagreement"
        for layer in model:
            assert classify_construction(entry, layer.prefix)[0] == expected
        assert rows["linears"][0]["input_sizes"] == [4, 8]
        assert [item["input_size"] for item in rows["linears"][0]["instances"]] == [4, 8]


def test_the_mtp_draft_census_hands_the_probe_to_the_drafts_own_binding(monkeypatch):
    """tessera#2747: the draft asks its module's get_draft_quant_config, which reads the
    checkpoint, so the probe must answer there for the build and be removed after."""
    import contextlib
    import types
    from types import SimpleNamespace as NS

    pytest.importorskip("torch")
    module = types.ModuleType("fake_qwen4_mtp")
    module.get_draft_quant_config = lambda config: "the checkpoint's quant config"
    Draft = type("Qwen4ExpMTP", (), {"__module__": "fake_qwen4_mtp"})
    monkeypatch.setitem(sys.modules, "fake_qwen4_mtp", module)
    seen = {}

    def initialize_model(*, vllm_config, model_config):
        seen.update(vllm=vllm_config, model=model_config,
                    quant=sys.modules[Draft.__module__].get_draft_quant_config(vllm_config))
        return Draft()

    utils = types.ModuleType("vllm.model_executor.model_loader.utils")
    utils.get_model_architecture = lambda config: (Draft, "Qwen4ExpMTP")
    utils.initialize_model = initialize_model
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.utils", utils)
    draft_config, overridden, probe = NS(dtype=None), NS(), object()
    config = NS(speculative_config=NS(draft_model_config=draft_config,
                                      apply_draft_overrides=lambda _: overridden))
    model, got_probe, got_config, got_model = census._build_mtp_draft(
        config, probe, "meta", lambda dtype: contextlib.nullcontext())
    assert isinstance(model, Draft) and got_probe is probe and got_model is draft_config
    assert seen == {"vllm": overridden, "model": draft_config, "quant": probe}
    assert got_config is overridden
    assert module.get_draft_quant_config(None) == "the checkpoint's quant config"
    del module.get_draft_quant_config
    with pytest.raises(ValueError, match="without get_draft_quant_config"):
        census._build_mtp_draft(config, probe, "meta", lambda dtype: contextlib.nullcontext())


def test_the_mtp_draft_census_records_the_stock_view_only(config_dir):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/tessera_construction_census.py"), str(config_dir),
         str(config_dir / "out.json"), "--dry-run", "--draft-mtp", "--runtime-image", "x"],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2 and "--draft-mtp records the stock view" in result.stderr
