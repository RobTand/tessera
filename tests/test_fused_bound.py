"""CPU checks for the error bounds that the fused kernel tests use."""

import math

import pytest


@pytest.fixture(scope="module")
def cpu():
    torch = pytest.importorskip("torch")
    import fused_bound

    return torch, fused_bound


@pytest.mark.parametrize("field", ["out", "r", "bound"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_inputs(cpu, field, value):
    torch, fb = cpu
    inputs = dict(out=torch.ones(3), r=torch.ones(3), bound=torch.ones(3))
    assert fb.check_within(**inputs, what="dense") == 0.0
    inputs[field][1:] = value
    with pytest.raises(AssertionError, match=f"dense: {field} has 2 non-finite"):
        fb.check_within(**inputs, what="dense")


@pytest.mark.parametrize("scale", [0, -1, math.nan, math.inf, -math.inf, True, False])
def test_invalid_scale(cpu, scale):
    torch, fb = cpu
    x = torch.ones(1)
    with pytest.raises(AssertionError, match="pair: scale"):
        fb.check_within(x, x, x, "pair", scale=scale)


def test_negative_bound(cpu):
    torch, fb = cpu
    x = torch.ones(3)
    with pytest.raises(AssertionError, match="route: bound has 2 negative"):
        fb.check_within(x, x, torch.tensor([-1., 0., -2.]), "route")


def test_overflow_in_the_scaled_bound(cpu):
    torch, fb = cpu
    x = torch.tensor([torch.finfo(torch.float64).max], dtype=torch.float64)
    with pytest.raises(AssertionError, match="pair: limit has 1 non-finite"):
        fb.check_within(x, -x, x, "pair", scale=2.0)


def test_zero_and_scaled_limits(cpu):
    torch, fb = cpu
    out = torch.tensor([[0., 2.], [0., 1.]], dtype=torch.bfloat16).t()
    r = torch.zeros(2, dtype=torch.float64)
    bound = torch.tensor([[-0.], [1.]])
    assert fb.check_within(out[:1], r, bound[:1], "zero") == 0.0
    ratio = fb.check_within(out, r, bound, "pair", scale=2.0)
    assert isinstance(ratio, float) and ratio == 1.0
    with pytest.raises(AssertionError, match=r"pair: 1 element.*worst ratio 2\.0000"):
        fb.check_within(out, r, bound, "pair")
    out[0, 0] = 1
    with pytest.raises(AssertionError, match="zero: 1 element.*worst ratio inf"):
        fb.check_within(out, r, bound, "zero", scale=2.0)


def test_exact_zero_route_in_dense_and_reduced_bounds(cpu):
    torch, fb = cpu
    x = torch.tensor([[1., 2.]], dtype=torch.float64)
    w = torch.tensor([[0., 0.], [2., 1.]], dtype=torch.float64)
    r, bound = fb.dense_bound("value", x, w, 2, rounded=False)
    assert r.tolist() == [[0., 4.]]
    assert bound[0, 0] == 0 < bound[0, 1]
    total, limit = fb.route_sum_bound(r, bound)
    assert total.tolist() == [4.] and limit.item() > bound.sum().item()
    assert fb.check_within(total.bfloat16(), total, limit, "sum") == 0.0
    assert fb.check_within(r.bfloat16(), r, bound, "routes") == 0.0
