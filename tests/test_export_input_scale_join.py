"""The fused A-side static scale is the MIN member scale, or a refusal.

``input_global_scale`` is capacity over amax -- the route hands it unmodified
to vLLM's quantiser, which stores ``e4m3(block_amax / 6 * scale)`` clamped at
448, so a value too large for the tensor's true amax saturates the stored
block scale and the peak activations clip silently.  A fused module's one GEMM
quantises one input tensor for every member, so the module must carry the
scale of the largest calibrated amax: the MINIMUM member scale.  The exporter
used to take the MAX (the smallest calibrated range -- the clipping
direction), copying the reduction vLLM's stock scheme applies to checkpoints
its calibrators already unified (flagged by RobTand/prismaquant#196; the
contract helpers there join min-scale / max-amax).

Members of a vLLM-fused module read the same input tensor, so two spellings
of one calibrated amax agree to within one bf16 ULP of the lattice the served
A side is cast to; a wider spread is two calibrations and is refused by
``tessera.fused.shared_input_global_scale`` rather than joined silently.  The
one-ULP line is declared policy, stricter than PrismaQuant's own join, which
unifies any spread (RobTand/tessera#283).
"""
from __future__ import annotations

import importlib.util
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from tessera.errors import GrammarError  # noqa: E402

exporter = importlib.import_module("tessera.export_serving")

BODY = "model.layers."
Q = BODY + "0.self_attn.q_proj.weight"
K = BODY + "0.self_attn.k_proj.weight"
V = BODY + "0.self_attn.v_proj.weight"
FUSED = BODY + "0.self_attn.qkv_proj"

#: One bf16 ULP at 1.0 -- the derived noise bound the join must accept.
BF16_ULP = 2.0 ** -7


@pytest.fixture(scope="module")
def solve_once():
    encode = importlib.import_module("tessera.encode")
    solve_cpu = encode._viterbi_window_cpu
    building = importlib.import_module("tessera.fixture_build").building
    solutions = {}

    def solve(tuples, wrows, table, window_bits, rate, cols, chunk, want_sse=True, nonfinite=None):
        args = (tuples, wrows, table, window_bits, rate, cols, chunk, want_sse)
        if building():
            return solve_cpu(*args, nonfinite)
        tensors = tuple(None if t is None else (t.shape, t.stride(), t.dtype, t.numpy().tobytes())
                        for t in (tuples, wrows, table))
        key = (tensors, window_bits, rate, cols, chunk, want_sse)
        if key not in solutions:
            solutions[key] = solve_cpu(*args, nonfinite)
        elif nonfinite is not None:
            nonfinite.logical_or_(solutions[key][0].lt(0).any())
        states, sse = solutions[key]
        return states.clone(), sse

    return solve


@pytest.fixture(autouse=True)
def reuse_identical_trellis(monkeypatch, solve_once):
    monkeypatch.setattr(importlib.import_module("tessera.encode"), "_viterbi_window_cpu", solve_once)


def _tensor(rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=g).bfloat16()


def _run(tmp_path, monkeypatch, scales, *extra):
    src = tmp_path / "src"
    src.mkdir()
    save_file({name: _tensor(64, 256, i).contiguous()
               for i, name in enumerate((Q, K, V))},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 256, "intermediate_size": 256,
    }))
    donor = tmp_path / "input_scales.safetensors"
    scale_map = (scales if isinstance(scales, dict)
                 else {name: value for name, value in zip((Q, K, V), scales)})
    save_file({name[: -len(".weight")] + ".input_global_scale":
               torch.tensor([value], dtype=torch.float32)
               for name, value in scale_map.items()},
              str(donor), metadata={"format": "pt"})
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(
        {name: {"grid": "E2M1x2", "q256": 896} for name in (Q, K, V)}))
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        ["export_tessera_serving.py", str(src), str(out),
         "--grid", "E2M1x2", "--q256", "896", "--device", "cpu", "--no-verify",
         "--plan-json", str(plan_path), "--input-scales", str(donor), *extra])
    exporter.main()
    return out


def _read_scale(path, key):
    with safe_open(str(path), framework="pt") as handle:
        return float(handle.get_tensor(key).float().reshape(-1)[0])


def test_the_fused_a_side_scale_is_the_min_member_scale(tmp_path, monkeypatch):
    """Members one calibration apart by rounding: the served scale is the MIN
    (the largest calibrated amax), not the max.  The pre-fix exporter wrote
    ``max(input_scales)`` -- the member with the SMALLEST range -- and every
    activation of the wider members above that range clipped silently."""
    out = _run(tmp_path, monkeypatch, (4.0, 4.0 * (1.0 + 2.0 ** -8), 4.0))
    written = _read_scale(out / "model.safetensors",
                          FUSED + ".trellis_input_global_scale")
    assert written == 4.0


def test_the_twin_members_all_carry_the_joined_scale(tmp_path, monkeypatch):
    """The stock twin exists to execute the same A side this export serves.
    vLLM reduces whatever the members carry into one scale per fused module
    (with only a warning when they differ), so per-member donor values in the
    twin serve vLLM's reduction, not this export's join.  Every member carries
    the joined value instead."""
    _run(tmp_path, monkeypatch, (4.0, 4.0 * (1.0 + 2.0 ** -8), 4.0),
         "--stock-twin", str(tmp_path / "twin"))
    for name in (Q, K, V):
        key = name[: -len(".weight")] + ".input_global_scale"
        assert _read_scale(tmp_path / "twin" / "model.safetensors", key) == 4.0


def test_member_scales_beyond_one_bf16_ulp_are_refused_by_name(tmp_path, monkeypatch):
    """A 2x spread is not calibration noise: it is two calibrations, and a
    joined value would serve a distribution nobody measured.  Refused where
    the bytes are decided, naming the members and the declared bound; the
    pre-fix exporter joined it silently (to the max -- the clipping side)."""
    def forbidden(*_args, **_kwargs):
        pytest.fail("fused W4A4 input_global_scale spread refusal arrived after encoding")

    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    with pytest.raises(GrammarError) as caught:
        _run(tmp_path, monkeypatch, (4.0, 2.0, 4.0))
    message = str(caught.value)
    assert "input_global_scale" in message
    assert BODY + "0.self_attn.k_proj" in message
    assert "bf16" in message
    assert not (tmp_path / "out").exists()


def test_missing_dense_member_input_scale_is_refused_before_encoding(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("missing dense W4A4 input_global_scale refusal arrived after encoding")

    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    missing = K[: -len(".weight")] + ".input_global_scale"
    with pytest.raises(SystemExit) as caught:
        _run(tmp_path, monkeypatch, {Q: 4.0, V: 4.0})
    message = str(caught.value)
    assert missing in message, message
    assert FUSED in message, message
    assert str(tmp_path / "input_scales.safetensors") in message, message
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0],
                         ids=["nan", "pos-inf", "neg-inf", "zero", "negative"])
def test_invalid_dense_member_input_scale_is_refused_before_encoding(
        tmp_path, monkeypatch, bad_scale):
    def forbidden(*_args, **_kwargs):
        pytest.fail("invalid dense W4A4 input_global_scale refusal arrived after encoding")

    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    with pytest.raises(GrammarError) as caught:
        _run(tmp_path, monkeypatch, (4.0, bad_scale, 4.0))
    message = str(caught.value)
    assert K[: -len(".weight")] + ".input_global_scale" in message, message
    assert "finite positive" in message, message
    assert not (tmp_path / "out").exists()


def test_a_spread_of_exactly_one_bf16_ulp_is_still_one_calibration(tmp_path, monkeypatch):
    """The bound is derived (one bf16 ULP -- the lattice the route casts the
    A tensor to), and the boundary itself passes: two faithful readings of one
    bf16 amax can land one lattice step apart."""
    out = _run(tmp_path, monkeypatch, (4.0, 4.0 * (1.0 + BF16_ULP), 4.0))
    written = _read_scale(out / "model.safetensors",
                          FUSED + ".trellis_input_global_scale")
    assert written == 4.0
