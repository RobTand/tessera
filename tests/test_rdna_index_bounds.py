"""Every RDNA register-direct family refuses index planes that point outside its words (#2517, #2593)."""
from types import SimpleNamespace

import pytest

from tessera.errors import GrammarError

torch = pytest.importorskip("torch")

ROWS, BITS, RATES = 64, 10, (1, 2)  # one tile, two sorted K groups
FAMILIES = ("W4A16", "W4A8", "W4A4")
KPERM, RATE_OFFSETS, EXPERT_OFFSETS = 2, 3, 4  # positions in the custom-op plane order


def _planes(family, *, projections=1, rows=ROWS, rates=RATES, inference=False):
    """Valid one-expert planes, in the order the custom ops take them."""
    g, tiles = len(rates), (rows + 63) // 64
    prefix = [0]
    for rate in rates:
        prefix.append(prefix[-1] + rate)
    span = (16 if family == "W4A4" else 32) * tiles * projections * prefix[-1]
    with torch.inference_mode(inference):
        index = (torch.arange(g, dtype=torch.int32)[None], torch.tensor([prefix], dtype=torch.int32),
                 torch.tensor([0, span], dtype=torch.int64))
    words = torch.zeros(span, dtype=torch.int32)
    if family == "W4A4":
        return [words, torch.zeros(1, tiles, projections, g, 16, dtype=torch.int16), *index,
                torch.zeros(1, projections, 1 << BITS, dtype=torch.uint8),
                torch.zeros(1, tiles, projections, g, 32, dtype=torch.uint8),
                torch.zeros(1, projections, 16, dtype=torch.uint8), torch.ones(1, projections)]
    table = torch.zeros(1, projections, 1 << BITS, dtype=torch.bfloat16 if family == "W4A16" else torch.uint8)
    return [words, torch.zeros(1, tiles, projections, g, 4, 16, dtype=torch.int16), *index,
            table, torch.ones(1, projections, rows)]


def _stack(family, planes, rows=ROWS):
    from tessera.rdna_fragment_wire import RDNAFragmentWire
    from tessera.rdna_fragment_wire_a4 import A4Fragment
    from tessera.rdna_regdirect import E4M3Stack
    from tessera.rdna_regdirect_bf16 import BF16Stack

    if family == "W4A4":
        return A4Fragment(*planes, rows, BITS)
    return (BF16Stack if family == "W4A16" else E4M3Stack)(RDNAFragmentWire(*planes[:5], rows, BITS), *planes[5:])


def _validate(family, stack):
    """The family's own pre-launch check, on a wire rebuilt from the same tensors, as each custom op does."""
    from dataclasses import replace
    from tessera import rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16

    if family == "W4A4":
        return rdna_regdirect_a4._wire(replace(stack))
    if family == "W4A8":
        return rdna_regdirect._weights(replace(stack.wire), stack.tables)
    return rdna_regdirect_bf16._weight_shape(replace(stack, wire=replace(stack.wire)))


MUTATIONS = {
    "kperm above groups": (KPERM, (0, 1), 2),
    "kperm below zero": (KPERM, (0, 0), -1),
    "kperm repeated": (KPERM, (0, 1), 0),
    "rate_offsets start": (RATE_OFFSETS, (0, 0), 1),
    "rate_offsets unsorted": (RATE_OFFSETS, (0, 1), 2),
    "rate_offsets rate 9": (RATE_OFFSETS, (0, 2), 10),
    "rate_offsets span": (RATE_OFFSETS, (0, 2), 2),
    "expert_offsets start": (EXPERT_OFFSETS, (0,), 1),
    "expert_offsets end": (EXPERT_OFFSETS, (1,), 2**40),
}


@pytest.mark.parametrize("through", ["tensor", "data"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_out_of_range_index_planes_are_refused_by_name(family, mutation, through):
    position, slot, value = MUTATIONS[mutation]
    planes = _planes(family)
    _validate(family, _stack(family, planes))  # positive control on the same tensors
    plane = planes[position]
    (plane.data if through == "data" else plane)[slot] = value  # a .data write skips the version counter
    with pytest.raises(GrammarError, match=mutation.split()[0]):
        _validate(family, _stack(family, planes))


@pytest.mark.parametrize("family", FAMILIES)
def test_caller_planes_are_read_on_every_call(family, monkeypatch):
    stack = _stack(family, _planes(family))
    _validate(family, stack)
    reads, tolist = [], torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: reads.append(t) or tolist(t))
    _validate(family, stack)
    assert len(reads) == 3, "expert_offsets, rate_offsets and kperm are read again"


@pytest.mark.parametrize("family", FAMILIES)
def test_inference_index_planes_are_checked(family):
    planes = _planes(family, inference=True)
    assert planes[KPERM].is_inference()
    _validate(family, _stack(family, planes))
    with torch.inference_mode():
        planes[KPERM][0, 1] = 0  # no version counter records this write
    with pytest.raises(GrammarError, match="kperm"):
        _validate(family, _stack(family, planes))


def _no_host_reads(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "tolist", lambda _: pytest.fail("an owner forward read indices on the host"))


@pytest.mark.parametrize("family", FAMILIES)
def test_dense_owner_checks_its_copies_before_the_first_apply(family, monkeypatch):
    """#2593: a one-role owner's first nonempty apply() can run inside HIP graph capture."""
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    planes = _planes(family)
    common = dict(role_rows=[ROWS], window_bits=[BITS], columns=16 * len(RATES), device="cpu")
    x, a_scale = torch.zeros(1, 16 * len(RATES), dtype=torch.bfloat16), None
    if family == "W4A4":
        owner = rdna_a4_dispatch.PreparedRdnaA4DenseModule(["role"], [_stack(family, planes)], input_global=1.,
                                                           **common)
        monkeypatch.setattr(rdna_quant, "e2m1_group16_ue4m3_static", lambda x, _: (
            x.new_zeros((x.shape[0], 8 * len(RATES)), dtype=torch.uint8),
            x.new_zeros((x.shape[0], len(RATES)), dtype=torch.uint8)))
        module = rdna_regdirect_a4
    else:
        owner = rdna_window_dispatch.PreparedRdnaWindowDenseModule(
            ["role"], [_stack(family, planes)], family="value" if family == "W4A16" else "e4m3", **common)
        module = rdna_regdirect_bf16 if family == "W4A16" else rdna_regdirect
        if family == "W4A8":
            x, a_scale = x.to(torch.float8_e4m3fn), torch.ones(1)
    planes[KPERM].data[0, 1] = 0  # the owner holds copies, not the caller's tensors
    monkeypatch.setattr(module, "_extension", lambda _: SimpleNamespace(run=lambda *args: None))
    _no_host_reads(monkeypatch)
    owner.apply(x, a_scale)


@pytest.mark.parametrize("family", FAMILIES)
def test_moe_owner_checks_its_copies_at_construction(family, monkeypatch):
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    hidden = 16 * len(RATES)
    w13 = _stack(family, _planes(family, projections=2))
    w2 = _stack(family, _planes(family, rows=hidden, rates=(1, 1, 2, 2)), rows=hidden)
    common = dict(device="cpu", experts=1, hidden=hidden, inter=ROWS, w13_window_bits=BITS, w2_window_bits=BITS)
    if family == "W4A4":
        owner = rdna_a4_dispatch.ResidentRdnaA4MoE(w13, w2, gs13=1., gs2=1., **common)
    else:
        owner = rdna_window_dispatch.ResidentRdnaWindowMoE(
            w13, w2, family="value" if family == "W4A16" else "e4m3", **common)
    _no_host_reads(monkeypatch)
    _validate(family, owner.w13)
    _validate(family, owner.w2)
