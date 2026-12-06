"""Every RDNA register-direct family refuses index planes that point outside its words (#2517, #2593)."""
from types import SimpleNamespace

import pytest

from tessera.errors import GrammarError

torch = pytest.importorskip("torch")

from _rdna_planes import rdna_planes as _planes  # noqa: E402

ROWS, BITS, RATES = 64, 10, (1, 2)  # one tile, two sorted K groups
FAMILIES = ("W4A16", "W4A8", "W4A4")
KPERM, RATE_OFFSETS, EXPERT_OFFSETS = 2, 3, 4  # positions in the custom-op plane order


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


def _dense_owner(family, planes):
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    common = dict(role_rows=[ROWS], window_bits=[BITS], columns=16 * len(RATES), device="cpu")
    if family == "W4A4":
        return rdna_a4_dispatch.PreparedRdnaA4DenseModule(["role"], [_stack(family, planes)], input_global=1.,
                                                          **common)
    return rdna_window_dispatch.PreparedRdnaWindowDenseModule(
        ["role"], [_stack(family, planes)], family="value" if family == "W4A16" else "e4m3", **common)


def _stand_in_kernels(monkeypatch):
    """Shape-only stand-ins for the native kernels and activation quantizers, so a CPU run can forward."""
    from tessera import rdna_quant, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16

    for module in (rdna_regdirect_bf16, rdna_regdirect, rdna_regdirect_a4):
        monkeypatch.setattr(module, "_extension", lambda _: SimpleNamespace(run=lambda *args: None))

    def e4m3(x):
        return x.to(torch.float8_e4m3fn), torch.ones(x.shape[0])

    monkeypatch.setattr(rdna_quant, "fp8_per_token_dynamic", e4m3)
    monkeypatch.setattr(rdna_quant, "e4m3_per_row_unfloored_t2", lambda x: (*e4m3(x), *e4m3(x)))
    monkeypatch.setattr(rdna_quant, "e2m1_group16_ue4m3_static", lambda x, _: (
        x.new_zeros((x.shape[0], x.shape[1] // 2), dtype=torch.uint8),
        x.new_zeros((x.shape[0], x.shape[1] // 16), dtype=torch.uint8)))


def _apply(family, owner, monkeypatch, m=1):
    """owner.apply() on m rows, with the kernels and quantizers replaced by stand-ins."""
    _stand_in_kernels(monkeypatch)
    x = torch.zeros(m, 16 * len(RATES), dtype=torch.bfloat16)
    if family == "W4A8":
        return owner.apply(x.to(torch.float8_e4m3fn), torch.ones(m))
    return owner.apply(x)


@pytest.mark.parametrize("family", FAMILIES)
def test_dense_owner_checks_its_copies_before_the_first_apply(family, monkeypatch):
    """#2593: a one-role owner's first nonempty apply() can run inside HIP graph capture."""
    planes = _planes(family)
    owner = _dense_owner(family, planes)
    planes[KPERM].data[0, 1] = 0  # the owner holds copies, not the caller's tensors
    _no_host_reads(monkeypatch)
    _apply(family, owner, monkeypatch)


HIDDEN = 16 * len(RATES)


def _moe_owner(family):
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch

    w13 = _stack(family, _planes(family, projections=2))
    w2 = _stack(family, _planes(family, rows=HIDDEN, rates=(1, 1, 2, 2)), rows=HIDDEN)
    common = dict(device="cpu", experts=1, hidden=HIDDEN, inter=ROWS, w13_window_bits=BITS, w2_window_bits=BITS)
    if family == "W4A4":
        return rdna_a4_dispatch.ResidentRdnaA4MoE(w13, w2, gs13=1., gs2=1., **common)
    return rdna_window_dispatch.ResidentRdnaWindowMoE(w13, w2, family="value" if family == "W4A16" else "e4m3",
                                                      **common)


def _routed(owner, w13_planes, w2_planes):
    """The owner's published routed op with zero tokens: it checks both plane sets and launches nothing."""
    from math import inf

    return owner._op(torch.empty(0, HIDDEN, dtype=torch.bfloat16), torch.empty(0, 2, dtype=torch.int32),
                     torch.empty(0, 2), None, w13_planes, w2_planes, ROWS, HIDDEN, BITS, BITS,
                     *owner._input_globals, False, inf)


def _plane_list(family, stack):
    return list(stack.planes()) if family == "W4A4" else [*stack.wire.planes(), stack.tables, stack.scales]


class _DevicePlane:
    """A CPU index plane that reports a CUDA device, so the capture check takes its device guard."""

    is_cuda = True

    def __init__(self, tensor, device):
        self.tensor, self.device = tensor, device

    def __getattr__(self, name):
        return getattr(self.tensor, name)


CUDA1 = torch.device("cuda", 1)
GEOMETRY = dict(tiles=1, projections=1, groups=len(RATES), words_per_slot_rate=32)
INDEX = {"expert_offsets": EXPERT_OFFSETS, "rate_offsets": RATE_OFFSETS, "kperm": KPERM}


def _capture_on_cuda1(monkeypatch):
    """Stand-ins for torch.cuda's device guard and capture query. The process's current device is
    cuda:0; cuda:1 captures once the returned flag is set."""
    from contextlib import contextmanager

    current, capturing = [torch.device("cuda", 0)], [False]

    @contextmanager
    def guard(target):
        current.append(torch.device(target))
        yield
        current.pop()

    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0] and current[-1] == CUDA1)
    return capturing


def test_capture_refuses_unchecked_planes_on_their_own_device(monkeypatch):
    """The planes, their words and the capture are on cuda:1."""
    from tessera.rdna_index_check import check_rdna_indices

    def wire():
        planes = _planes("W4A16")
        return SimpleNamespace(words=_DevicePlane(planes[0], CUDA1),
                               **{name: _DevicePlane(planes[i], CUDA1) for name, i in INDEX.items()})

    capturing = _capture_on_cuda1(monkeypatch)
    owned = wire()
    check_rdna_indices(owned, **GEOMETRY, own=True)  # before the capture
    capturing[0] = True
    check_rdna_indices(owned, **GEOMETRY)  # an owner's checked planes need no host read
    with pytest.raises(GrammarError, match="graph capture"):
        check_rdna_indices(wire(), **GEOMETRY)


@pytest.mark.parametrize("name", sorted(INDEX))
def test_index_planes_off_the_words_device_are_refused_before_any_read(name, monkeypatch):
    """One index plane is on a capturing cuda:1; words and the other planes are on the CPU."""
    from tessera.rdna_index_check import check_rdna_indices

    _capture_on_cuda1(monkeypatch)[0] = True
    planes = _planes("W4A16")
    index = {other: planes[i] for other, i in INDEX.items()}
    index[name] = _DevicePlane(index[name], CUDA1)
    monkeypatch.setattr(torch.Tensor, "tolist", lambda _: pytest.fail("an index plane was read on the host"))
    with pytest.raises(GrammarError, match=f"^{name} must share the words device"):
        check_rdna_indices(SimpleNamespace(words=planes[0], **index), **GEOMETRY)


@pytest.mark.parametrize("family", FAMILIES)
def test_moe_owner_checks_its_copies_at_construction(family, monkeypatch):
    owner = _moe_owner(family)
    _no_host_reads(monkeypatch)
    assert _routed(owner, *owner._planes()).shape == (0, HIDDEN)


@pytest.mark.parametrize("family", FAMILIES)
def test_dense_owner_tensors_are_not_checked_planes(family):
    """named_tensors() declares the owner's storage; passing it to the published op is a caller's call."""
    owner = _dense_owner(family, _planes(family))
    with pytest.raises(GrammarError):
        _dense_call(family, [tensor for _, tensor in owner.named_tensors()],
                    torch.empty(0, 16 * len(RATES), dtype=torch.bfloat16))


@pytest.mark.parametrize("family", FAMILIES)
def test_moe_w13_and_w2_hand_out_copies(family, monkeypatch):
    owner = _moe_owner(family)
    w13, w2 = owner.w13, owner.w2
    (w13 if family == "W4A4" else w13.wire).kperm.data[0, 1] = 0  # a write through the public reference
    with pytest.raises(GrammarError, match="kperm"):
        _routed(owner, _plane_list(family, w13), _plane_list(family, w2))
    _no_host_reads(monkeypatch)
    assert _routed(owner, *owner._planes()).shape == (0, HIDDEN)
    assert torch.equal(list(owner._planes())[0][KPERM], torch.arange(len(RATES), dtype=torch.int32)[None])


OPS = ("W4A16", "W4A8", "W4A8 two-term", "W4A4")


def _dense_call(op, planes, x, roles=1, kperm_roles=None):
    """The published dense op for ``op`` with one-role planes repeated for ``roles`` roles."""
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch as w

    lists = [[plane] * roles for plane in planes]
    lists[KPERM] = [planes[KPERM]] * (roles if kperm_roles is None else kperm_roles)
    rows, bits = [ROWS] * roles, [BITS] * roles
    if op == "W4A16":
        return w._rdna_dense_bf16(x, *lists, rows, bits)
    if op == "W4A8":
        return w._rdna_dense_e4m3(x, None, *lists, rows, bits)
    if op == "W4A8 two-term":
        return w._rdna_dense_e4m3_t2(x, *lists, rows, bits)
    return rdna_a4_dispatch._rdna_dense_e2m1(x, *lists, rows, bits, 1.)


@pytest.mark.parametrize("op", OPS)
def test_zero_token_dense_ops_check_the_planes(op):
    planes = _planes(op.split()[0])
    x = torch.empty(0, 16 * len(RATES), dtype=torch.bfloat16)
    assert _dense_call(op, planes, x).shape == (0, ROWS)
    planes[KPERM].data[0, 1] = 0
    with pytest.raises(GrammarError, match="kperm"):
        _dense_call(op, planes, x)


@pytest.mark.parametrize("side", ["w13", "w2"])
@pytest.mark.parametrize("op", OPS)
def test_zero_token_routed_ops_check_the_planes(op, side):
    from math import inf
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch as w

    family, hidden = op.split()[0], 16 * len(RATES)
    planes = {"w13": _planes(family, projections=2), "w2": _planes(family, rows=hidden, rates=(1, 1, 2, 2))}
    fn = {"W4A16": w._rdna_routed_bf16, "W4A8": w._rdna_routed_e4m3, "W4A8 two-term": w._rdna_routed_e4m3_t2,
          "W4A4": rdna_a4_dispatch._rdna_routed_e2m1}[op]
    args = (torch.empty(0, hidden, dtype=torch.bfloat16), torch.empty(0, 2, dtype=torch.int32), torch.empty(0, 2),
            None, planes["w13"], planes["w2"], ROWS, hidden, BITS, BITS, *((1., 1.) if family == "W4A4" else ()),
            False, inf)
    assert fn(*args).shape == (0, hidden)
    planes[side][KPERM].data[0, 1] = 0
    with pytest.raises(GrammarError, match="kperm"):
        fn(*args)


@pytest.mark.parametrize("mode", ["zero tokens", "one token", "fake"])
@pytest.mark.parametrize("op", OPS)
def test_dense_ops_refuse_per_role_lists_of_other_lengths(op, mode, monkeypatch):
    """Two 64-row roles but one kperm: zip() dropped the second role and its columns."""
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import FakeTensorMode

    _stand_in_kernels(monkeypatch)
    with FakeTensorMode() if mode == "fake" else nullcontext():
        planes = _planes(op.split()[0])
        x = torch.zeros(0 if mode == "zero tokens" else 1, 16 * len(RATES), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="role_rows has 2, kperm has 1$"):
            _dense_call(op, planes, x, roles=2, kperm_roles=1)


@pytest.mark.parametrize("extra", [-1, 1])
@pytest.mark.parametrize("op", OPS)
def test_routed_ops_refuse_plane_lists_of_other_lengths(op, extra):
    from math import inf
    from tessera.serving import rdna_a4_dispatch, rdna_window_dispatch as w

    family = op.split()[0]
    w13, w2 = _planes(family, projections=2), _planes(family, rows=HIDDEN, rates=(1, 1, 2, 2))
    w13 = w13[:extra] if extra < 0 else w13 + w13[:extra]
    fn = {"W4A16": w._rdna_routed_bf16, "W4A8": w._rdna_routed_e4m3, "W4A8 two-term": w._rdna_routed_e4m3_t2,
          "W4A4": rdna_a4_dispatch._rdna_routed_e2m1}[op]
    with pytest.raises(ValueError, match="planes in w13_planes"):
        fn(torch.empty(0, HIDDEN, dtype=torch.bfloat16), torch.empty(0, 2, dtype=torch.int32), torch.empty(0, 2),
           None, w13, w2, ROWS, HIDDEN, BITS, BITS, *((1., 1.) if family == "W4A4" else ()), False, inf)


def _reload(owner):
    import io

    buffer = io.BytesIO()
    torch.save(owner, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@pytest.mark.parametrize("family", FAMILIES)
def test_reloaded_owners_check_their_planes_once_at_load(family, monkeypatch):
    dense, moe = _reload(_dense_owner(family, _planes(family))), _reload(_moe_owner(family))
    _no_host_reads(monkeypatch)
    for _ in range(2):
        _apply(family, dense, monkeypatch)
        assert _routed(moe, *moe._planes()).shape == (0, HIDDEN)


@pytest.mark.parametrize("family", FAMILIES)
def test_reload_refuses_tampered_index_planes(family):
    dense, moe = _dense_owner(family, _planes(family)), _moe_owner(family)
    owner = "_PreparedRdnaA4DenseModule__stacks" if family == "W4A4" else "_PreparedRdnaWindowDenseModule__stacks"
    stack = getattr(dense, owner)[0]
    (stack if family == "W4A4" else stack.wire).kperm.data[0, 1] = 0  # a pickle carrying a bad plane
    list(moe._planes())[0][KPERM].data[0, 1] = 0
    for tampered in (dense, moe):
        with pytest.raises(GrammarError, match="kperm"):
            _reload(tampered)


@pytest.mark.parametrize("family", FAMILIES)
def test_moe_pickles_from_before_private_stacks_still_load(family, monkeypatch):
    """A pickle from 3e69afda8 or master keeps the stacks under w13 and w2."""
    import pickle

    owner = _moe_owner(family)
    state = {("w13" if name == "_w13" else "w2" if name == "_w2" else name): value
             for name, value in owner.__dict__.items()}
    legacy = object.__new__(type(owner))
    legacy.__dict__.update(state)
    restored = object.__new__(type(owner))
    restored.__setstate__(state)
    assert "w13" in state and "_w13" not in state, "__setstate__ must not change the caller's dict"
    for loaded in (restored, pickle.loads(pickle.dumps(legacy))):
        with monkeypatch.context() as patch:
            _no_host_reads(patch)
            assert _routed(loaded, *loaded._planes()).shape == (0, HIDDEN)
