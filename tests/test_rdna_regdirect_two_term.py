"""Check the optional activation pair at the Python to HIP boundary."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from tessera import rdna_regdirect as rd
from tessera.errors import GrammarError


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_forward_passes_both_planes(monkeypatch, dtype):
    inputs = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=lambda _, planes, *args: inputs.append(planes)))
    monkeypatch.setattr(rd, "_weights", lambda *_: ())
    wire = SimpleNamespace(seeds=torch.empty(1, 1, 1), rows=3, window_bits=10)
    hi, lo = torch.arange(32, dtype=torch.uint8).reshape(2, 16).view(dtype).chunk(2)
    s_hi, s_lo, sw = torch.tensor([[0.31]]), torch.tensor([[0.0073]]), torch.ones(1, 1, 3)
    rd.forward(wire, None, sw, hi, s_hi)
    rd.forward(wire, None, sw, hi, s_hi, x_lo=lo, a_scale_lo=s_lo)
    single, pair = inputs
    for planes in (single, pair):
        assert torch.equal(planes[0], hi.view(torch.uint8))
        assert planes[1] is s_hi and planes[2] is sw
    assert len(single) == 3 and len(pair) == 5
    assert torch.equal(pair[3], lo.view(torch.uint8))
    assert pair[4] is s_lo


@pytest.mark.parametrize("change,field", [
    ("missing_x", "x_lo"), ("missing_scale", "a_scale_lo"),
    ("x_shape", "x_lo"), ("x_dtype", "x_lo"), ("x_device", "x_lo"), ("x_strides", "x_lo"),
    ("scale_shape", "a_scale_lo"), ("scale_dtype", "a_scale_lo"), ("scale_device", "a_scale_lo"),
    ("scale_strides", "a_scale_lo"), ("both_scale_shapes", "scale"), ("both_scale_dtypes", "scale"),
])
def test_refuses_invalid_pair_before_build(change, field):
    x = torch.zeros(2, 16, dtype=torch.uint8)
    scale = torch.ones(2, 1)
    lo = {"missing_x": None, "x_shape": x[:, :8], "x_dtype": x.view(torch.float8_e4m3fn),
          "x_device": x.to("meta"), "x_strides": x.T.contiguous().T}.get(change, x)
    if change == "both_scale_shapes":
        scale = scale.T
    if change == "both_scale_dtypes":
        scale = scale.half()
    s_lo = {"missing_scale": None, "scale_shape": scale.reshape(-1), "scale_dtype": scale.double(),
            "scale_device": scale.to("meta"), "scale_strides": torch.ones(2, 2)[:, :1]}.get(change, scale)
    with pytest.raises(GrammarError, match=field):
        rd.forward(None, None, None, x, scale, x_lo=lo, a_scale_lo=s_lo)
