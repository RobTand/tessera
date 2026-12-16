"""Shared fixtures for export moe write tests."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import pytest
torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
export = importlib.import_module("tessera.export_serving")
from cpu_trellis_memo import _cpu_trellis_memo  # noqa: F401  re-exported
from export_serving_support import _declare_fixture_geometry
HIDDEN, MOE_INTER, EXPERTS = 128, 512, 4
LAYER = "model.language_model.layers.1"
STACK = f"{LAYER}.mlp.experts"


def _config():
    return {"architectures": ["Glm5NextForConditionalGeneration"],
            "text_config": {"hidden_size": HIDDEN, "moe_intermediate_size": MOE_INTER,
                            "num_hidden_layers": 2, "n_routed_experts": EXPERTS}}


def _checkpoint(experts=EXPERTS, projections=("gate_proj", "up_proj", "down_proj"),
                skip=(), inter=MOE_INTER):
    """A miniature of the real 4-layer GLM: one dense layer, one routed MoE layer.

    The weights are RANDOM rather than zero: a trellis over an all-zero tile
    encodes to a degenerate scale plane, and a round trip that only ever sees
    zeros proves nothing about a wire.
    """
    generator = torch.Generator().manual_seed(11)

    def normal(*shape):
        return torch.randn(*shape, generator=generator) * 0.02

    tensors = {
        f"model.language_model.layers.0.mlp.gate_proj.weight": normal(2 * HIDDEN, HIDDEN),
        f"model.language_model.layers.0.mlp.up_proj.weight": normal(2 * HIDDEN, HIDDEN),
        f"model.language_model.layers.0.mlp.down_proj.weight": normal(HIDDEN, 2 * HIDDEN),
        f"{LAYER}.mlp.shared_experts.gate_proj.weight": normal(inter, HIDDEN),
        f"{LAYER}.mlp.shared_experts.up_proj.weight": normal(inter, HIDDEN),
        f"{LAYER}.mlp.shared_experts.down_proj.weight": normal(HIDDEN, inter),
        f"{LAYER}.mlp.gate.weight": normal(experts, HIDDEN),
        "lm_head.weight": normal(HIDDEN, HIDDEN),
        "model.embed_tokens.weight": normal(HIDDEN, HIDDEN),
    }
    for index in range(experts):
        for projection in projections:
            if (index, projection) in skip:
                continue
            shape = (HIDDEN, inter) if projection == "down_proj" else (inter, HIDDEN)
            tensors[f"{STACK}.{index}.{projection}.weight"] = normal(*shape)
    return tensors


def _write(tmp_path: Path, tensors, config=None) -> Path:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    safetensors_torch.save_file({k: v.contiguous() for k, v in tensors.items()},
                                str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps(config or _config()))
    return src


def _export(tmp_path, monkeypatch, tensors, plan, *extra, config=None):
    """Run the exporter over ``tensors`` with ``plan``; return the out dir."""
    config = _config() if config is None else config
    text_config = config["text_config"]
    _declare_fixture_geometry(monkeypatch, hidden=text_config["hidden_size"],
                              mlp_inter=2 * text_config["hidden_size"],
                              shared_inter=text_config["moe_intermediate_size"])
    src = _write(tmp_path, tensors, config)
    out = tmp_path / "out"
    argv = ["export", str(src), str(out), "--grid", "E4M3", "--q256", "1024",
            # The synthetic architecture is censused, and its attention
            # projections are ``never_offered`` on the pinned runtime.  Passing
            # them through at source precision is the SAFE resolution and the
            # one this fixture wants; it is not a way around the gate, which
            # still runs and still names them.
            "--passthrough-unrouted", *extra]
    if plan is not None:
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps(plan))
        argv += ["--plan-json", str(plan_path)]
    monkeypatch.setattr("sys.argv", argv)
    export.main()
    return out


EMBED = "model.embed_tokens.weight"


def host_pinned_export(tmp_path, monkeypatch, *extra, placement="host_pinned", out="out"):
    """Export one routed stack beside an untied 130-row BF16 vocabulary whose input table the plan places.

    130 rows pad to 192, so a TP2 cut holds 96 and 34 rows: no table is a whole number of pages.
    Returns ``(source, output, tensors, plan)``.
    """
    generator = torch.Generator().manual_seed(3169)
    tensors = {f"{STACK}.0.{p}.weight": torch.randn((HIDDEN, MOE_INTER) if p == "down_proj" else (MOE_INTER, HIDDEN),
                                                    generator=generator) * 0.02
               for p in ("gate_proj", "up_proj", "down_proj")}
    tensors |= {name: torch.randn(130, HIDDEN, generator=generator).bfloat16() for name in (EMBED, "lm_head.weight")}
    config = _config()
    config["text_config"].update(n_routed_experts=1, vocab_size=130, tie_word_embeddings=False)
    plan = {STACK: {"grid": "E4M3", "q256": 1024}, EMBED: {"passthrough": "BF16", "placement": placement}}
    _declare_fixture_geometry(monkeypatch, hidden=HIDDEN, mlp_inter=2 * HIDDEN, shared_inter=MOE_INTER)
    src = _write(tmp_path, tensors, config)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(tmp_path / out), "--grid", "E4M3", "--q256", "1024",
                                     "--passthrough-unrouted", "--device", "cpu", "--fit-tp-size", "2",
                                     "--plan-json", str(tmp_path / "plan.json"), *extra])
    export.main()
    return src, tmp_path / out, tensors, plan
