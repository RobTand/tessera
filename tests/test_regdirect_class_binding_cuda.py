"""The register-direct binding behind ``routed_class_dispatch`` equals one direct launch.

Three storage classes on two streams must write the same bytes as one launch over every
expert: the binding passes absolute expert bounds, the full superblock prefix and scratch
indexed by absolute work unit.  A captured graph replays with new routing in place.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA device required for the register-direct kernel", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "regdirect_stage1"))
from fragment_synth import make_stack  # noqa: E402

from tessera import regdirect_routed as rr  # noqa: E402
from tessera.regdirect_binding import RegDirectClassKernel  # noqa: E402
from tessera import routed_class_dispatch as rcd  # noqa: E402
from tessera.routed_fused import _make_dispatch_resources, _routing_tables  # noqa: E402

E, TOP_K, HIDDEN, INTER = 6, 2, 512, 256
CLASSES = ((0, 2), (2, 4), (4, 6))
LIMIT = 10.0


def _routing(kernel, parameters, ids, weights):
    """The class build's own tables, at every width this binding declares (8, 64, 128 routes)."""
    widths = rcd.declared_route_widths(kernel, ids.shape[0], range(len(CLASSES)), parameters)
    return _routing_tables(ids, weights, E, ids.device, widths)


def _stacks(device):
    gate_up = make_stack(0, E, INTER, HIDDEN // 32, [(4, 3, 8), (3, 3, 16), (4, 4, 16)] * 2, 11, device)
    down = make_stack(2, E, HIDDEN, INTER // 64, [(4, 3, 2), (3, 3, 4), (4, 4, 4)] * 2, 12, device)
    return {0: rr.FragmentStack(**gate_up), 2: rr.FragmentStack(**down)}


def _inputs(m, mode, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    rows, k = (m, HIDDEN) if mode == 0 else (m * TOP_K, INTER)
    x = (torch.randn(rows, k, device=device, generator=g) * 0.5).to(torch.float8_e4m3fn)
    return x, torch.rand(rows, device=device, generator=g) * 0.1 + 0.01


def _ids(m, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    ids = torch.stack([torch.randperm(E, device=device, generator=g)[:TOP_K] for _ in range(m)]).to(torch.int32)
    return ids, torch.rand(m, TOP_K, device=device, generator=g)


def _run(kernel, resources, parameters, mode, x, a_scale, routing, out, *, classes):
    rows_out = out.shape[0]
    xz, scale = kernel.prepare_input(x, a_scale, x.shape[0], "e4m3", x.device)
    starts, ends = [c[0] for c in classes], [c[1] for c in classes]
    rcd.dispatch_class_projection(mode, xz, scale, routing, parameters=parameters, starts=starts, ends=ends,
                                  issue_order=list(range(len(classes))), counters=None, resources=resources,
                                  mul_weight=mode == 2, limit=LIMIT, a_row_mode=0 if mode == 0 else 1, out=out)
    assert out.shape[0] == rows_out


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("m", [1, 150, 400])        # route tiles 1 (decode), 8 and 16
def test_class_dispatch_equals_one_launch(mode, m):
    device = torch.device("cuda")
    stacks = _stacks(device)
    kernel = RegDirectClassKernel(E, TOP_K, device)
    parameters = {"regdirect": {m: st.planes() for m, st in stacks.items()}}
    resources = _make_dispatch_resources(device, kernel)
    stack = stacks[mode]
    ids, w = _ids(m, 5 + m, device)
    routing = _routing(kernel, parameters, ids, w)
    x, a_scale = _inputs(m, mode, 7 + m, device)
    outs = []
    for classes in (((0, E),), CLASSES):
        out = torch.zeros(m * TOP_K, stack.rows, dtype=torch.bfloat16, device=device)
        _run(kernel, resources, parameters, mode, x, a_scale, routing, out, classes=classes)
        torch.cuda.synchronize()
        outs.append(out)
    assert outs[0].abs().sum() > 0
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("m", [1, 16])
def test_graph_replay_follows_new_routing(mode, m):
    device = torch.device("cuda")
    stacks = _stacks(device)
    kernel = RegDirectClassKernel(E, TOP_K, device)
    parameters = {"regdirect": {m: st.planes() for m, st in stacks.items()}}
    resources = _make_dispatch_resources(device, kernel)
    stack = stacks[mode]
    ids, w = _ids(m, 21, device)
    routing = _routing(kernel, parameters, ids, w)
    x, a_scale = _inputs(m, mode, 22, device)
    out = torch.zeros(m * TOP_K, stack.rows, dtype=torch.bfloat16, device=device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _run(kernel, resources, parameters, mode, x, a_scale, routing, out, classes=CLASSES)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(kernel, resources, parameters, mode, x, a_scale, routing, out, classes=CLASSES)
    for seed in (31, 32, 33):
        ids2, w2 = _ids(m, seed, device)
        fresh = _routing(kernel, parameters, ids2, w2)
        for name in ("offsets", "flat_sorted", "rw_sorted"):
            getattr(routing, name).copy_(getattr(fresh, name))
        for bm, prefix in fresh.prefixes.items():
            routing.prefixes[bm].copy_(prefix)
        x2, s2 = _inputs(m, mode, seed + 100, device)
        x.copy_(x2)
        a_scale.copy_(s2)
        graph.replay()
        want = torch.zeros_like(out)
        _run(kernel, resources, parameters, mode, x, a_scale, fresh, want, classes=CLASSES)
        torch.cuda.synchronize()
        assert torch.equal(out, want), f"replay with routing seed {seed} differs from eager"


def _native_case(rt=1, parts=2, mode=0, two_term=False):
    rows, ks, routes = rr.TILE, 4, rt * 8 + 2
    st = make_stack(mode, 1, rows, ks, [(4, 3, 2)], 13, "cuda")
    stack = rr.FragmentStack(**st)
    width = RegDirectClassKernel(1, 1, "cuda", two_term_act=two_term).geometry(mode, 1, stack.planes()).superblock * rt
    geom = rr.Geometry(rt, width, parts, rows // (64 if mode == 0 and rt == 16 else rr.TILE), 8)
    part, arrive = rr.scratch(geom, 1, routes, "cuda")
    x = torch.ones((routes, stack.k), device="cuda").to(torch.float8_e4m3fn)
    args = dict(mode=mode, payload=stack.planes() + (part, arrive), geom=geom, x_zero_row=rr.with_zero_row(x),
                a_scale=torch.ones(routes, device="cuda"), offsets=torch.tensor([0, routes], dtype=torch.int32, device="cuda"),
                sorted_routes=torch.arange(routes, dtype=torch.int32, device="cuda"), route_weight=None,
                item_off=torch.tensor([0, (routes + width - 1) // width], dtype=torch.int32, device="cuda"), e0=0, e1=1,
                out=torch.empty(routes, rows + 2, dtype=torch.bfloat16, device="cuda")[:, :rows],
                top_k=1, a_row_mode=0, mul_weight=False, limit=LIMIT)
    return st, args


@pytest.mark.parametrize("dtype", [torch.float8_e5m2, torch.int8, torch.bool, torch.uint8])
def test_native_abi_requires_e4m3_x(dtype):
    st, args = _native_case(parts=1, mode=2)
    st["table"].fill_(0x38)  # E4M3 1.0
    st["wscale"].fill_(1)
    codes = torch.zeros_like(args["x_zero_row"], dtype=torch.uint8)
    codes[:-1, 0] = 0x38
    args["x_zero_row"] = codes.view(torch.float8_e4m3fn)
    rr.forward(**args)
    assert torch.all(args["out"] == 1)

    args["x_zero_row"] = args["x_zero_row"].float().to(dtype)
    x = args["x_zero_row"][:-1]
    with pytest.raises(rr.GrammarError, match="E4M3"):
        RegDirectClassKernel(1, 1, x.device).prepare_input(x, args["a_scale"], len(x), "e4m3", x.device)
    with pytest.raises(RuntimeError, match=r"\bx requires .*Float8_e4m3fn"):
        rr.forward(**args)
        pytest.fail(f"native forward accepted {dtype} and returned {args['out'][0, 0].item()}")


@pytest.mark.parametrize("rt,parts,two_term", [(1, 2, False), (1, 2, True), (8, 1, False), (16, 1, False), (8, 1, True), (16, 1, True)])
def test_swiglu_preserves_nan_and_dumps_each_experts_weights(rt, parts, two_term):
    from fragment_synth import reference_decode

    st, args = _native_case(rt, parts, two_term=two_term)
    expected = reference_decode(st, 0)
    args["dump"] = torch.full_like(expected.unsqueeze(0), 0xff)
    st["wscale"][0, 0, 0] = float("nan")
    st["wscale"][0, 1, 1] = float("nan")
    if two_term:
        x_lo = torch.ones_like(args["x_zero_row"][:-1])
        x_lo[-1].zero_()
        a_scale_lo = torch.full_like(args["a_scale"], 0.125)
        a_scale_lo[-1] = float("nan")
        args["x_lo"] = rr.with_zero_row(x_lo)
        args["a_scale_lo"] = a_scale_lo
    rr.forward(**args)
    torch.testing.assert_close(args["dump"][0], expected, rtol=0, atol=0)
    assert args["out"][:, :2].isnan().all()
    if two_term:
        assert args["out"][:-1, 2:].isfinite().all()
        assert args["out"][-1].isnan().all()
    else:
        assert args["out"][:, 2:].isfinite().all()


@pytest.mark.parametrize("field", ["table_device", "table_alignment", "x_alignment", "out_stride", "top_k",
                                   "a_row_mode", "part", "arrive", "overlap", "x_lo_overlap"])
def test_native_abi_refuses_invalid_operands(field):
    _, args = _native_case(two_term=field == "x_lo_overlap")
    # No work items. Even the unfixed kernel cannot dereference the invalid operand.
    args["e1"] = args["e0"]
    if field == "x_lo_overlap":
        args.update(x_lo=args["x_zero_row"], a_scale_lo=args["a_scale"])
    rr.forward(**args)
    planes = list(args["payload"])
    table = planes[rr.PAYLOAD_FIELDS.index("table")]
    if field == "table_device":
        planes[6] = table.cpu()
    elif field == "table_alignment":
        planes[6] = table.new_empty((table.numel() + 1,))[1:].view_as(table)
    elif field == "x_alignment":
        x = args["x_zero_row"]
        args["x_zero_row"] = x.new_empty((x.numel() + 1,))[1:].view_as(x)
    elif field == "out_stride":
        out = args["out"]
        args["out"] = out.new_empty((out.shape[1], out.shape[0])).T
    elif field in ("top_k", "a_row_mode"):
        args[field] = 0 if field == "top_k" else 3
    elif field in ("part", "arrive"):
        i = -2 if field == "part" else -1
        planes[i] = planes[i][:1]
    elif field == "x_lo_overlap":
        x = args["x_zero_row"]
        args["x_lo"] = planes[-2].view(x.dtype)[:x.numel()].view_as(x)
        args["a_scale_lo"] = args["a_scale"].clone()
    else:
        planes[0] = planes[-2].view(torch.int32)[:planes[0].numel()]
    args["payload"] = planes
    pattern = "aligned" if field.endswith("_alignment") else (
        "overlap" if field.endswith("overlap") else (
            field.split("_")[0] if field not in ("top_k", "a_row_mode") else field))
    with pytest.raises(RuntimeError, match=pattern):
        rr.forward(**args)


@pytest.mark.parametrize("two_term_act", [False, True])
def test_split_k_graphs_share_weights_and_keep_private_partials(two_term_act):
    stack = rr.FragmentStack(**make_stack(2, 1, rr.TILE, 4, [(4, 3, 2)], 31, "cuda"))
    stack.table.fill_(0x38)  # E4M3 1.0.
    stack.wscale.fill_(1)
    kernel = RegDirectClassKernel(1, 1, "cuda", two_term_act=two_term_act)
    geom = kernel.geometry(2, 1, stack.planes())
    assert geom.k_parts > 1
    part, arrive = rr.scratch(geom, 1, 1, "cuda")
    part.fill_(float("nan"))
    parameters = {"regdirect": {2: stack.planes() + (part, arrive)}}
    ids = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    routing = _routing_tables(ids, torch.ones_like(ids).float(), 1, ids.device, (geom.superblock,))
    graphs = []
    for value in (1, 2):
        resources = _make_dispatch_resources(ids.device, kernel)
        if two_term_act:
            x = torch.full((1, stack.k), value, dtype=torch.bfloat16, device="cuda")
            x[:, stack.k // 2:] = value * 1.0625
            scale = None
        else:
            x = torch.full((1, stack.k), value, device="cuda").to(torch.float8_e4m3fn)
            scale = torch.ones(1, device="cuda")
        out = torch.empty((1, stack.rows), dtype=torch.bfloat16, device="cuda")
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            _run(kernel, resources, parameters, 2, x, scale, routing, out, classes=((0, 1),))
        graphs.append((graph, stream, resources, x, scale, out))
    for graph, stream, *_ in graphs:
        with torch.cuda.stream(stream):
            graph.replay()
    torch.cuda.synchronize()
    factor = stack.k + stack.k // 32 if two_term_act else stack.k
    for value, (*_, out) in enumerate(graphs, 1):
        assert torch.equal(out, torch.full_like(out, value * factor))
    assert part.isnan().all()
    assert not arrive.any()


@pytest.mark.parametrize("label,packed", [
    ("ra_1", 1 | (3 << 4) | (2 << 8)),
    ("ra_6", 6 | (3 << 4) | (2 << 8)),
    ("rb_1", 3 | (1 << 4) | (2 << 8)),
    ("rb_6", 3 | (6 << 4) | (2 << 8)),
    ("ksa_neg", 3 | (4 << 4) | (-1 << 8)),
    ("ksa_gt_ks", 3 | (4 << 4) | (5 << 8)),
])
def test_validate_planes_refuses_forged_rate_and_preserves_cuda_context(label, packed):
    _, good_args = _native_case(rt=1, parts=1)
    planes = list(good_args["payload"])
    planes[rr.PAYLOAD_FIELDS.index("rate")] = torch.tensor([packed], dtype=torch.int32, device="cuda")
    with pytest.raises(rr.GrammarError, match="rates|ksa"):
        rr.validate_planes(0, planes)
    # The refusal happened once on host before launch, so the CUDA context stays clean.
    rr.forward(**good_args)
    torch.cuda.synchronize()


def test_validate_planes_refuses_r3_sized_wire_with_r5_rate():
    rows, ks = rr.TILE, 4
    st = make_stack(0, 1, rows, ks, [(3, 3, 4)], 91, "cuda")
    zeros = torch.zeros(4096, dtype=torch.uint8, device="cuda")
    planes = [st[name] for name in rr.PAYLOAD_FIELDS[:-1]] + [zeros]
    planes[rr.PAYLOAD_FIELDS.index("rate")] = torch.tensor([5 | (5 << 4) | (4 << 8)], dtype=torch.int32, device="cuda")
    with pytest.raises(rr.GrammarError, match="wire|hist"):
        rr.validate_planes(0, planes)
    torch.cuda.synchronize()


def _native_two_expert_case():
    rows, ks, routes = rr.TILE, 4, 4
    st = make_stack(0, 2, rows, ks, [(2, 5, 2), (3, 4, 2)], 93, "cuda")
    stack = rr.FragmentStack(**st)
    geom = rr.Geometry(1, 8, 1, rows // rr.TILE, 4)
    part, arrive = rr.scratch(geom, 2, routes, "cuda")
    x = torch.ones((routes, stack.k), device="cuda").to(torch.float8_e4m3fn)
    args = dict(mode=0, payload=stack.planes() + (part, arrive), geom=geom, x_zero_row=rr.with_zero_row(x),
                a_scale=torch.ones(routes, device="cuda"),
                offsets=torch.tensor([0, 2, routes], dtype=torch.int32, device="cuda"),
                sorted_routes=torch.arange(routes, dtype=torch.int32, device="cuda"), route_weight=None,
                item_off=torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"), e0=0, e1=2,
                out=torch.empty(routes, rows, dtype=torch.bfloat16, device="cuda"),
                top_k=1, a_row_mode=0, mul_weight=False, limit=LIMIT)
    return st, args


@pytest.mark.parametrize("kind", ["negative", "upper_bound", "duplicate", "device"])
def test_validate_planes_refuses_forged_kperm_and_preserves_cuda_context(kind):
    st, good_args = _native_two_expert_case()
    rr.validate_planes(0, good_args["payload"])
    kperm = st["kperm"].clone()
    if kind == "device":
        kperm = kperm.cpu()
    else:
        kperm[-1, 0] = {"negative": -1, "upper_bound": kperm.shape[1], "duplicate": kperm[-1, 1]}[kind]
    planes = list(good_args["payload"])
    planes[rr.PAYLOAD_FIELDS.index("kperm")] = kperm
    with pytest.raises(rr.GrammarError, match="kperm"):
        rr.validate_planes(0, planes)
    rr.forward(**good_args)
    torch.cuda.synchronize()


@pytest.mark.parametrize("field,kind", [
    ("expert_word0", "negative"),
    ("expert_word0", "out_of_range"),
    ("expert_word0", "swapped"),
    ("expert_word0", "perturbed"),
    ("expert_hist0", "negative"),
    ("expert_hist0", "out_of_range"),
    ("expert_hist0", "swapped"),
    ("expert_hist0", "perturbed"),
])
def test_validate_planes_refuses_forged_expert_offsets_and_preserves_cuda_context(field, kind):
    st, good_args = _native_two_expert_case()
    need_wire, need_hist = rr.validate_planes(0, good_args["payload"])
    assert need_wire == st["wire"].numel()
    assert need_hist == st["hist"].numel()
    rr.forward(**good_args)
    torch.cuda.synchronize()
    planes = list(good_args["payload"])
    idx = rr.PAYLOAD_FIELDS.index(field)
    orig = st[field]
    total = st["wire" if field == "expert_word0" else "hist"].numel()
    if kind == "negative":
        forged = torch.tensor([0, -1], dtype=torch.int64, device="cuda")
    elif kind == "out_of_range":
        forged = torch.tensor([0, total], dtype=torch.int64, device="cuda")
    elif kind == "swapped":
        forged = torch.tensor([int(orig[1]), 0], dtype=torch.int64, device="cuda")
    else:
        forged = torch.tensor([0, int(orig[1]) + 1], dtype=torch.int64, device="cuda")
    planes[idx] = forged
    with pytest.raises(rr.GrammarError, match=field):
        rr.validate_planes(0, planes)
    # The refusal happened once on host before launch, so the CUDA context stays clean.
    rr.forward(**good_args)
    torch.cuda.synchronize()


def test_validate_planes_refuses_during_graph_capture():
    _, good_args = _native_case(rt=1, parts=1)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(rr.GrammarError, match="capture"):
        with torch.cuda.graph(graph, stream=side):
            rr.validate_planes(0, good_args["payload"])
    torch.cuda.current_stream().wait_stream(side)
    rr.forward(**good_args)
    torch.cuda.synchronize()


def test_eager_forward_and_class_dispatch_have_zero_host_sync():
    from torch.profiler import ProfilerActivity, profile

    device = torch.device("cuda")
    stacks = _stacks(device)
    kernel = RegDirectClassKernel(E, TOP_K, device)
    parameters = {"regdirect": {m: st.planes() for m, st in stacks.items()}}
    resources = _make_dispatch_resources(device, kernel)
    ids, w = _ids(4, 77, device)
    routing = _routing(kernel, parameters, ids, w)
    x0, s0 = _inputs(4, 0, 78, device)
    xz0, sc0 = kernel.prepare_input(x0, s0, x0.shape[0], "e4m3", x0.device)
    out0 = torch.zeros(4 * TOP_K, stacks[0].rows, dtype=torch.bfloat16, device=device)

    # Warm up once so JIT/allocators are hot before auditing profiler events.
    _run(kernel, resources, parameters, 0, x0, s0, routing, out0, classes=CLASSES)
    _, native_args = _native_case(rt=1, parts=1)
    rr.forward(**native_args)
    torch.cuda.synchronize()

    def assert_zero_sync_and_d2h(label, fn):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
        torch.cuda.synchronize()
        bad = [
            e.name
            for e in prof.events()
            if "cudaStreamSynchronize" in e.name
            or "DtoH" in e.name
            or "DeviceToHost" in e.name
            or "cudaMemcpyAsync" in e.name
        ]
        assert not bad, f"{label} issued unexpected host sync / D2H copy: {bad}"

    assert_zero_sync_and_d2h("direct rr.forward", lambda: rr.forward(**native_args))
    assert_zero_sync_and_d2h(
        "3-class dispatch_class_projection",
        lambda: rcd.dispatch_class_projection(
            0, xz0, sc0, routing, parameters=parameters,
            starts=[c[0] for c in CLASSES], ends=[c[1] for c in CLASSES],
            issue_order=list(range(len(CLASSES))), counters=None, resources=resources,
            mul_weight=False, limit=LIMIT, a_row_mode=0, out=out0,
        ),
    )


@pytest.mark.parametrize("case,expected_msg", [
    ("rate_decode", "regdirect_routed: unsupported rate (expected 2..5)"),
    ("ksa_oob_decode", "regdirect_routed: ksa out of [0, KS]"),
    ("word0_overflow_decode", "regdirect_routed: expert_word0 out of wire bounds"),
    ("hist0_neg_prefill", "regdirect_routed: expert_hist0 out of hist bounds"),
])
def test_device_kernel_asserts_on_bypassed_forged_rate_and_offset(case, expected_msg):
    import subprocess

    # Pre-warm extension build in parent so child loads the cached library without JIT compile.
    rr._ext()
    script = f"""
import os, sys, torch
sys.path.insert(0, os.path.join({os.path.dirname(__file__)!r}, "..", "experiments", "regdirect_stage1"))
from fragment_synth import make_stack
from tessera import regdirect_routed as rr

case = {case!r}
rt = 8 if case == "hist0_neg_prefill" else 1
rows, ks = rr.TILE, 4
routes = rt * 8
st = make_stack(0, 1, rows, ks, [(4, 3, 2)], 13, "cuda")
stack = rr.FragmentStack(**st)
geom = rr.Geometry(rt, rt * 8, 1, rows // rr.TILE, 4)
part, arrive = rr.scratch(geom, 1, routes, "cuda")
planes = list(stack.planes())
if case == "rate_decode":
    planes[rr.PAYLOAD_FIELDS.index("rate")] = torch.tensor([6 | (3 << 4) | (2 << 8)], dtype=torch.int32, device="cuda")
elif case == "ksa_oob_decode":
    planes[rr.PAYLOAD_FIELDS.index("rate")] = torch.tensor([3 | (4 << 4) | (5 << 8)], dtype=torch.int32, device="cuda")
elif case == "word0_overflow_decode":
    planes[rr.PAYLOAD_FIELDS.index("expert_word0")] = torch.tensor([(1 << 63) - 1], dtype=torch.int64, device="cuda")
elif case == "hist0_neg_prefill":
    planes[rr.PAYLOAD_FIELDS.index("expert_hist0")] = torch.tensor([-1], dtype=torch.int64, device="cuda")
x = torch.ones((routes, stack.k), device="cuda").to(torch.float8_e4m3fn)
rr.forward(
    0, planes + [part, arrive], geom, rr.with_zero_row(x), torch.ones(routes, device="cuda"),
    torch.tensor([0, routes], dtype=torch.int32, device="cuda"),
    torch.arange(routes, dtype=torch.int32, device="cuda"), None,
    torch.tensor([0, 1], dtype=torch.int32, device="cuda"), 0, 1,
    torch.empty(routes, rows, dtype=torch.bfloat16, device="cuda"),
    top_k=1, a_row_mode=0, mul_weight=False, limit=10.0,
)
torch.cuda.synchronize()
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, f"expected device assertion failure for {case}, got exit 0"
    assert "illegal instruction" not in combined.lower(), f"expected CUDA_KERNEL_ASSERT, got __trap(): {combined}"
    assert expected_msg in combined, f"expected {expected_msg!r} in output:\n{combined}"


@pytest.mark.parametrize("mode", [0, 2])
def test_r2_through_r5_graph_capture_and_replay(mode):
    from fragment_synth import reference_decode

    device = torch.device("cuda")
    gu_profiles = [(2, 2, 16), (5, 5, 16), (2, 3, 8), (3, 4, 8), (4, 5, 8), (2, 5, 8)]
    dn_profiles = [(2, 2, 4), (5, 5, 4), (2, 3, 2), (3, 4, 2), (4, 5, 2), (2, 5, 2)]
    raw = {
        0: make_stack(0, E, INTER, HIDDEN // 32, gu_profiles, 41, device),
        2: make_stack(2, E, HIDDEN, INTER // 64, dn_profiles, 42, device),
    }
    for st in raw.values():
        st["table"] = (st["table"].int() % 9 - 4).to(torch.float8_e4m3fn).view(torch.uint8)
        st["wscale"] = (st["wscale"] * 1024).ceil() / 256
    stacks = {k: rr.FragmentStack(**st) for k, st in raw.items()}
    kernel = RegDirectClassKernel(E, TOP_K, device)
    parameters = {"regdirect": {k: st.planes() for k, st in stacks.items()}}
    resources = _make_dispatch_resources(device, kernel)
    stack = stacks[mode]
    weights = [reference_decode(raw[mode], e).view(torch.float8_e4m3fn).double() for e in range(E)]
    m = 8
    ids, w = _ids(m, 51, device)
    routing = _routing(kernel, parameters, ids, w)
    g = torch.Generator(device=device).manual_seed(52)
    arows = m if mode == 0 else m * TOP_K
    x = torch.randint(-4, 5, (arows, stack.k), device=device, generator=g).to(torch.float8_e4m3fn)
    a_scale = (torch.arange(arows, device=device) % 5 + 1).float() / 4.0
    out = torch.zeros(m * TOP_K, stack.rows, dtype=torch.bfloat16, device=device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _run(kernel, resources, parameters, mode, x, a_scale, routing, out, classes=CLASSES)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(kernel, resources, parameters, mode, x, a_scale, routing, out, classes=CLASSES)
    ids2, w2 = _ids(m, 53, device)
    fresh = _routing(kernel, parameters, ids2, w2)
    for name in ("offsets", "flat_sorted", "rw_sorted"):
        getattr(routing, name).copy_(getattr(fresh, name))
    for bm, prefix in fresh.prefixes.items():
        routing.prefixes[bm].copy_(prefix)
    g2 = torch.Generator(device=device).manual_seed(54)
    x2 = torch.randint(-4, 5, (arows, stack.k), device=device, generator=g2).to(torch.float8_e4m3fn)
    s2 = (torch.arange(arows, device=device) % 3 + 1).float() / 4.0
    x.copy_(x2)
    a_scale.copy_(s2)
    graph.replay()
    want = torch.zeros_like(out)
    _run(kernel, resources, parameters, mode, x, a_scale, fresh, want, classes=CLASSES)
    torch.cuda.synchronize()
    assert out.abs().sum() > 0
    assert torch.equal(out, want)
    # Independently verify replayed outputs against FP64 reference decode (not just eager self-match).
    off = fresh.offsets.tolist()
    for e in range(E):
        if off[e] == off[e + 1]:
            continue
        pos = torch.arange(off[e], off[e + 1], device=device)
        flat = fresh.flat_sorted[pos].long()
        arow = flat // TOP_K if mode == 0 else pos
        yrow = pos if mode == 0 else flat
        z = (x2.double()[arow] * s2[arow, None] @ weights[e].transpose(1, 2)) * stack.wscale[e, :, None, :]
        if mode == 2:
            ref = (z[0] * fresh.rw_sorted[pos, None]).bfloat16()
            assert torch.equal(out[yrow], ref)
        else:
            gate, up = z.bfloat16().double()
            gate = gate.clamp(max=LIMIT)
            ref = gate.sigmoid() * gate * up.clamp(-LIMIT, LIMIT)
            err = 6 * torch.finfo(torch.float32).eps * ref.abs()
            assert (out[yrow] >= (ref - err).float().bfloat16()).all()
            assert (out[yrow] <= (ref + err).float().bfloat16()).all()


@pytest.mark.parametrize("field", ["x_zero_row", "a_scale", "x_lo", "a_scale_lo", "route_weight", "out", "wscale"])
def test_borrowed_negative_view(field):
    _, args = _native_case(mode=2, two_term=True)
    args.update(x_lo=args["x_zero_row"], a_scale_lo=args["a_scale"], mul_weight=True,
                route_weight=torch.ones_like(args["a_scale"]))
    if field == "wscale":
        planes = list(args["payload"])
        index = rr.PAYLOAD_FIELDS.index(field)
        planes[index] = planes[index]._neg_view()
        args["payload"] = planes
    else:
        args[field] = args[field]._neg_view()
    with pytest.raises(RuntimeError, match="negative view"):
        rr.forward(**args)


@pytest.mark.parametrize("field", ["bf16", "fp8", "scale"])
def test_single_term_prepare_refuses_borrowed_negative_view(field):
    from tessera.serving.native_ops import require_native_fp8_quant

    require_native_fp8_quant("single-term input validation")
    x = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    scale = None
    if field != "bf16":
        x = x.to(torch.float8_e4m3fn)
        scale = torch.ones(1, device=x.device)
    if field == "scale":
        scale = scale._neg_view()
    else:
        x = x._neg_view()
    with pytest.raises(rr.GrammarError, match="negative view"):
        RegDirectClassKernel(1, 1, x.device).prepare_input(x, scale, 1, "e4m3", x.device)
