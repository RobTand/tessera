"""``tessera::routed_regdirect_classes``: the register-direct MoE as one explicit opaque operation.

``opcheck`` verifies the schema, the fake kernel and that the operation preserves its inputs. Its output matches
direct launches across class splits.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                           reason="CUDA device required for the register-direct kernel")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "regdirect_stage1"))
from fragment_synth import make_stack  # noqa: E402

from tessera import regdirect_routed as rr  # noqa: E402
from tessera import routed_fused as rf  # noqa: E402

E, TOP_K, HIDDEN, INTER, LIMIT = 6, 2, 512, 256, 10.0


def test_input_weight_requires_one_route_before_dispatch():
    from tessera import regdirect_op
    from tessera.errors import GrammarError

    x = torch.ones(2, 4, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    planes = [torch.empty(2, 2, 4)] * 9
    resources = rf._DispatchResources((), None, (), torch.empty(0), None)
    key = rf._retain_dispatch_resources(resources)
    with pytest.raises(GrammarError, match="apply_router_weight_on_input is only implemented for topk=1"):
        regdirect_op.routed_regdirect_classes(x, ids, torch.ones_like(ids).float(), None, planes, planes,
                                              [], [], [0], [2], [0], key, True, 10.0)
    with pytest.raises(GrammarError, match=r"\[T, top_k\]"):
        regdirect_op.routed_regdirect_classes(x, ids[:, 0], torch.ones(2), None, planes, planes,
                                              [], [], [0], [2], [0], key, True, 10.0)


def _layer(device, *, two_term_act: bool = False):
    from tessera import regdirect_op
    from tessera.serving.native_ops import require_native_fp8_quant
    # A serve attests the activation quantizer at load (it registers vLLM's operators); so does this test.
    require_native_fp8_quant("tests/test_regdirect_op_cuda.py")
    stacks = {0: rr.FragmentStack(**make_stack(0, E, INTER, HIDDEN // 32, [(4, 3, 8), (3, 3, 16), (4, 4, 16)] * 2, 11, device)),
              2: rr.FragmentStack(**make_stack(2, E, HIDDEN, INTER // 64, [(4, 3, 2), (3, 3, 4), (4, 4, 4)] * 2, 12, device))}
    kernel = rr.RegDirectClassKernel(E, TOP_K, device, two_term_act=two_term_act)
    parameters = {"regdirect": {m: st.planes() for m, st in stacks.items()}}
    return stacks, kernel, regdirect_op.bind(parameters, kernel, device)


def _inputs(m, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    ids = torch.stack([torch.randperm(E, device=device, generator=g)[:TOP_K] for _ in range(m)]).to(torch.int32)
    return (torch.randn(m, HIDDEN, device=device, generator=g) * 0.5).to(torch.bfloat16), ids, \
        torch.rand(m, TOP_K, device=device, generator=g)


def _op(bound, x, ids, w, spans):
    gu, dn, gus, dns, _resources, key = bound
    return torch.ops.tessera.routed_regdirect_classes(x, ids, w, None, gu, dn, gus, dns, [s[0] for s in spans],
                                                      [s[1] for s in spans], list(range(len(spans))), key, False, LIMIT)


@_CUDA
@pytest.mark.parametrize("m", [1, 150])
def test_opcheck_declares_every_mutation(m):
    device = torch.device("cuda")
    _, _, bound = _layer(device)
    gu, dn, gus, dns, _resources, key = bound
    x, ids, w = _inputs(m, 3, device)
    torch.library.opcheck(torch.ops.tessera.routed_regdirect_classes.default,
                          (x, ids, w, None, gu, dn, gus, dns, [0, 3], [3, 6], [0, 1], key, False, LIMIT),
                          test_utils=("test_schema", "test_faketensor"))


@_CUDA
@pytest.mark.parametrize("m", [1, 16, 400])
def test_output_is_independent_of_the_class_split_and_equals_direct_launches(m):
    device = torch.device("cuda")
    stacks, kernel, bound = _layer(device)
    x, ids, w = _inputs(m, 7 + m, device)
    one = _op(bound, x, ids, w, [(0, E)])
    three = _op(bound, x, ids, w, [(0, 2), (2, 4), (4, 6)])
    torch.cuda.synchronize()
    assert torch.equal(one, three)

    # The same flow from direct launches, without the dispatcher.
    from tessera.routed_class_dispatch import declared_route_widths
    parameters = {"regdirect": {0: tuple(bound[0]) + tuple(bound[2]), 2: tuple(bound[1]) + tuple(bound[3])}}
    routing = rf._routing_tables(ids, w, E, ids.device, declared_route_widths(kernel, m, [0], parameters))
    xq, a1 = kernel.prepare_input(x, None, m, "e4m3", device)
    act = torch.empty((routing.routes, INTER), dtype=torch.bfloat16, device=device)
    g0 = kernel.geometry(0, m, parameters["regdirect"][0])
    stacks[0].launch(g0, xq, a1, routing.offsets, routing.flat_sorted, None, routing.superblocks(g0.superblock), 0, E,
                     act, *rr.scratch(g0, E, routing.routes, device), top_k=TOP_K, a_row_mode=0, mul_weight=False, limit=LIMIT)
    aq, a2 = kernel.prepare_input(act, None, routing.routes, "e4m3", device)
    routed = torch.empty((routing.routes, HIDDEN), dtype=torch.bfloat16, device=device)
    g2 = kernel.geometry(2, m, parameters["regdirect"][2])
    stacks[2].launch(g2, aq, a2, routing.offsets, routing.flat_sorted, routing.rw_sorted,
                     routing.superblocks(g2.superblock), 0, E, routed, *rr.scratch(g2, E, routing.routes, device), top_k=TOP_K,
                     a_row_mode=1, mul_weight=True, limit=float("inf"))
    want = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
    rf._ext("e4m3mma").token_sum(routed, want, TOP_K)
    torch.cuda.synchronize()
    assert one.abs().sum() > 0
    assert torch.equal(one, want)


@_CUDA
@pytest.mark.parametrize("m", [1, 4])
def test_routed_regdirect_classes_two_term_act_uses_fused_quant_and_matches_direct(m, monkeypatch):
    from tessera import two_term_fp8, two_term_fp8_cuda
    from tessera.routed_class_dispatch import declared_route_widths

    device = torch.device("cuda")
    stacks, kernel, bound = _layer(device, two_term_act=True)
    x, ids, w = _inputs(m, 37 + m, device)

    orig_eager = two_term_fp8.quantize_e4m3_two_term
    orig_packed = two_term_fp8_cuda.quantize_e4m3_two_term_packed
    calls = []

    def spy_packed(t, *, pad_zero_row=False):
        calls.append((tuple(t.shape), pad_zero_row))
        return orig_packed(t, pad_zero_row=pad_zero_row)

    def forbid_eager(t):
        raise AssertionError("eager quantize_e4m3_two_term must not be called in two_term_act CUDA op")

    monkeypatch.setattr(two_term_fp8_cuda, "quantize_e4m3_two_term_packed", spy_packed)
    monkeypatch.setattr(two_term_fp8, "quantize_e4m3_two_term", forbid_eager)
    one = _op(bound, x, ids, w, [(0, E)])
    three = _op(bound, x, ids, w, [(0, 2), (2, 4), (4, 6)])
    torch.cuda.synchronize()
    assert len(calls) == 4
    assert all(pad is True for _, pad in calls)
    assert torch.equal(one, three)

    # Compare against direct launches quantized via the eager FP32 reference.
    parameters = {"regdirect": {0: tuple(bound[0]) + tuple(bound[2]), 2: tuple(bound[1]) + tuple(bound[3])}}
    routing = rf._routing_tables(ids, w, E, ids.device, declared_route_widths(kernel, m, [0], parameters))
    hi1, sh1, lo1, sl1 = orig_eager(x)
    act = torch.empty((routing.routes, INTER), dtype=torch.bfloat16, device=device)
    g0 = kernel.geometry(0, m, parameters["regdirect"][0])
    stacks[0].launch(g0, rr.with_zero_row(hi1), sh1, routing.offsets, routing.flat_sorted, None,
                     routing.superblocks(g0.superblock), 0, E, act, *rr.scratch(g0, E, routing.routes, device),
                     top_k=TOP_K, a_row_mode=0, mul_weight=False, limit=LIMIT,
                     x_lo=rr.with_zero_row(lo1), a_scale_lo=sl1)
    hi2, sh2, lo2, sl2 = orig_eager(act)
    routed = torch.empty((routing.routes, HIDDEN), dtype=torch.bfloat16, device=device)
    g2 = kernel.geometry(2, m, parameters["regdirect"][2])
    stacks[2].launch(g2, rr.with_zero_row(hi2), sh2, routing.offsets, routing.flat_sorted, routing.rw_sorted,
                     routing.superblocks(g2.superblock), 0, E, routed, *rr.scratch(g2, E, routing.routes, device),
                     top_k=TOP_K, a_row_mode=1, mul_weight=True, limit=float("inf"),
                     x_lo=rr.with_zero_row(lo2), a_scale_lo=sl2)
    want = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
    rf._ext(TOKEN_SUM_LIBRARY := "e4m3mma").token_sum(routed, want, TOP_K)
    torch.cuda.synchronize()
    assert one.abs().sum() > 0
    assert torch.equal(one, want)
