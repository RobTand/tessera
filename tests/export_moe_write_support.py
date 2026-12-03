"""Shared fixtures for export moe write tests."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import pytest
torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
export = importlib.import_module("tessera.export_serving")
from export_serving_support import _declare_fixture_geometry
HIDDEN, MOE_INTER, EXPERTS = 128, 512, 4
LAYER = "model.language_model.layers.1"
STACK = f"{LAYER}.mlp.experts"


def _cpu_trellis_memo():
    import tessera.encode as encoder
    from tessera.export import stamped_fixture_id
    stamped_fixture_id()
    solve, solutions = encoder._viterbi_window_cpu, {}
    def solve_once(tuples, wrows, table, window_bits, rate, cols, chunk, want_sse=True, nonfinite=None):
        key = (tuple(None if t is None else (t.dtype, t.shape, t.stride(), t.numpy().tobytes())
                     for t in (tuples, wrows, table)), window_bits, rate, cols, chunk, want_sse)
        if key not in solutions:
            solutions[key] = solve(tuples, wrows, table, window_bits, rate, cols, chunk, want_sse, nonfinite)
        elif nonfinite is not None:
            nonfinite.logical_or_(solutions[key][0].lt(0).any())
        states, sse = solutions[key]
        return states.clone(), sse
    return encoder, "_viterbi_window_cpu", solve_once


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
