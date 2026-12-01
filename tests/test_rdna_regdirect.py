"""The Wave32 packer, independent window replay and native build boundary."""
from dataclasses import fields
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from tessera.decode import replay_window
from tessera.errors import GrammarError
from tessera.wire import pack_body, unpack_body


def sample(steps, projections, rows, window):
    rng = torch.Generator().manual_seed(7521)
    rates = tuple(r for r in steps for _ in range(16))
    codes = torch.stack([torch.randint(1 << r, (projections, rows), generator=rng) for r in rates], -1)
    start = torch.randint(1, 1 << window, (projections, len(rates)), generator=rng)
    tables = torch.randint(256, (projections, 1 << window), dtype=torch.uint8, generator=rng)
    return codes, start, tables, rates


@pytest.mark.parametrize("window", range(10, 15))
@pytest.mark.parametrize("group,projections", [("down", 1), ("gate_up", 2)])
def test_disk_and_wave32_coordinates(window, group, projections):
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_fragment

    steps = (8, 3, 4, 1, 7, 4, 2, 6, 5)
    rows = 139
    codes, start, tables, rates = sample(steps, projections, rows, window)
    planes = [pack_body(c, rates) for c in codes]
    wire = repack_fragment(planes, rates, rows=rows, cols=len(rates), projection_group=group,
                           window_bits=window, initial_state=torch.zeros_like(start), start_state=start)
    decoded = decode_rdna_fragment(wire, tables)
    shared = decode_rdna_fragment(wire, tables[:1])
    order = sorted(range(len(steps)), key=steps.__getitem__)
    assert wire.kperm.tolist() == [order]
    assert wire.rate_offsets[0].diff().tolist() == [steps[i] for i in order]
    stride = sum(steps) * 32
    assert wire.expert_offsets.tolist() == [0, 3 * projections * stride]
    assert decoded.shape == (1, projections, rows, len(rates))
    for p, plane in enumerate(planes):
        body = unpack_body(plane, rates, rows, device="cpu")
        for s, g in enumerate(order):
            r, columns = steps[g], slice(g * 16, (g + 1) * 16)
            states = replay_window(body[:, columns], window, r, start[p, columns])
            assert torch.equal(decoded[0, p, :, columns], tables[p][states])
            assert torch.equal(shared[0, p, :, columns], tables[0][states])
            before = torch.cat((start[p, columns][None], states))[:-1:16]
            seeds = wire.seeds[0, :, p, s].reshape(-1, 16)
            assert torch.equal(seeds[:len(before)], before)
            # Read a physical dword without using the CPU decoder or its bit extractor.
            for t, b, u, h, j in [(0, 3, 8, 1, 7), (1, 1, 15, 0, 2), (2, 0, 10, 1, 5)]:
                base = (t * projections + p) * stride + 32 * sum(steps[i] for i in order[:s])
                lane = u + 16 * h
                stream = sum((int(wire.words[base + q * 32 + lane]) & 0xffffffff) << (32 * q)
                             for q in range(r))
                assert (stream >> ((8 * b + j) * r)) & ((1 << r) - 1) == body[t * 64 + b * 16 + u, g * 16 + h * 8 + j]
    assert wire.seeds.nbytes == 128 * 3 * projections * len(steps)
    assert wire.residency_bytes() == (4 * 3 * projections * stride + wire.seeds.nbytes
                                      + 4 * (2 * len(steps) + 1) + 16)
    assert wire.residency_bytes() == sum(t.nbytes for f in fields(wire)
                                         if isinstance(t := getattr(wire, f.name), torch.Tensor))


@pytest.mark.parametrize("rows", [1, 16, 63, 64, 65])
def test_experts_with_different_strides_and_initial_states(rows):
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes
    from tessera.rdna_regdirect import resident_bytes

    cases = [sample(steps, 1, rows, 12) for steps in [(1, 1), (8, 3)]]
    codes, starts, tables, rates = zip(*cases)
    wire = repack_codes(torch.stack(codes), rates, projection_group="down", window_bits=12,
                        initial_state=torch.stack(starts))
    decoded = decode_rdna_fragment(wire, torch.stack(tables))
    shared_table = tables[0][0]
    shared = decode_rdna_fragment(wire, shared_table.expand(2, 1, -1))
    for te in (0, 1, 2):
        assert resident_bytes(rows, rates, projection_group="down", window_bits=12,
                              table_experts=te, tables_per_expert=1) == (
            wire.residency_bytes() + te * shared_table.nbytes + 4 * len(cases) * rows)
    for e, (body, start, tab, schedule) in enumerate(cases):
        for k in (0, 16):
            cols = slice(k, k + 16)
            states = replay_window(body[0, :, cols], 12, schedule[k], start[0, cols])
            assert torch.equal(decoded[e, 0, :, cols], tab[0, states])
            assert torch.equal(shared[e, 0, :, cols], shared_table[states])


@pytest.mark.parametrize("change,error", [("rate", "rate"), ("mixed", "16"), ("window", "window"),
                                          ("start", "state"), ("code", "code")])
def test_repack_refusals(change, error):
    from tessera.rdna_fragment_wire import repack_codes

    body, start, _, rates = sample((2,), 1, 17, 10)
    if change == "rate":
        rates = (9,) * 16
    elif change == "mixed":
        rates = (1,) + rates[1:]
    elif change == "start":
        start[0, 0] = 1024
    elif change == "code":
        body[0, 0, 0] = 4
    with pytest.raises(GrammarError, match=error):
        repack_codes(body, rates, projection_group="down", window_bits=9 if change == "window" else 10,
                     start_state=start)


def test_lds_budget(tmp_path):
    from tessera.rdna_regdirect import lds_bytes, resident_bytes

    with pytest.raises(TypeError, match="arch"):
        lds_bytes(14, 1)
    for window in range(10, 15):
        for tables in (1, 2):
            assert lds_bytes(window, tables, arch="gfx1201") == tables * 2 ** window
            assert lds_bytes(window, tables, arch="gfx1151", dump=True) == tables * 2 ** window
            half = tables * 2 ** (window + 1)
            assert lds_bytes(window, tables, arch="gfx1151") == min(65536, half + 512)
    with pytest.raises(GrammarError, match="integer"):
        resident_bytes(1.5, (4,) * 16, projection_group="down", window_bits=12)
    with pytest.raises(GrammarError, match="tables"):
        lds_bytes(14, 1.0, arch="gfx1201")

    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "launch_plan"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-I",
                    root / "src/tessera/serving/csrc", root / "tests/csrc/test_rdna_regdirect.hip",
                    "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_build_refusals(monkeypatch):
    from tessera import rdna_regdirect as rd

    cpu = torch.empty(1)
    monkeypatch.setenv("TESSERA_LOAD_BUILT", "")
    with pytest.raises(RuntimeError, match="tessera_rdna_regdirect: TESSERA_LOAD_BUILT"):
        rd._extension(cpu)
    monkeypatch.delenv("TESSERA_LOAD_BUILT")
    with pytest.raises(ValueError, match="ROCm"):
        rd._extension(cpu)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rd.rdna_quant, "probed_platform_token", lambda device, torch: "gfx1100")
    with pytest.raises(ValueError, match="gfx1151.*gfx1201.*gfx1100"):
        rd._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))


def test_read_only_source_staging(monkeypatch, tmp_path):
    from torch.utils import cpp_extension
    from tessera import rdna_regdirect as rd

    from tessera.jit_build_lock import GUARDED_BUILD_SUFFIX

    build = tmp_path / ("ext" + GUARDED_BUILD_SUFFIX)
    build.mkdir()
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *a, **k: str(build))
    monkeypatch.setattr(rd.rdna_quant, "ensure_toolchain_on_path", lambda *_: None)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(rd.rdna_quant, "probed_platform_token", lambda *_: "gfx1151")
    pinned = []
    monkeypatch.setattr(rd.rdna_quant, "pin_build_arch", lambda arch, _: pinned.append(arch))
    monkeypatch.setattr(cpp_extension, "load", lambda **settings: settings)
    rd.rdna_quant._load.cache_clear()
    try:
        call = rd._extension(SimpleNamespace(is_cuda=True, device="cuda:0"))
    finally:
        rd.rdna_quant._load.cache_clear()
    assert pinned == ["gfx1151"]
    assert call.get("keep_intermediates", True) is not False
    assert call["sources"] == [str(build / "rdna_regdirect.cu")]
    assert "--offload-arch=gfx1151" in call["extra_cuda_cflags"]
    source = Path(rd.__file__).parent / "serving" / "csrc"
    files = ["rdna_regdirect.cu", "rdna_regdirect.cuh", "rdna_wmma.cuh"]
    contents = [(source / name).read_bytes() for name in files]
    assert [(build / name).read_bytes() for name in files] == contents
    assert sha256(b"".join(sha256(data).digest() for data in contents)).hexdigest() in call["name"]


@pytest.mark.parametrize("limit", [float("nan"), -float("inf"), 0., -1.])
def test_rejects_invalid_limit(monkeypatch, limit):
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    body, _, table, rates = sample((4,), 2, 1, 10)
    wire = repack_codes(body, rates, projection_group="gate_up", window_bits=10)
    monkeypatch.setattr(rd, "_extension", lambda x: SimpleNamespace(run=lambda *args: None))
    with pytest.raises(GrammarError, match="swiglu_limit"):
        rd.forward(wire, table, torch.ones(1, 2, 1), torch.zeros(1, 16, dtype=torch.uint8),
                   torch.ones(1), limit=limit)


def reference_swiglu(gate, up, limit):
    # Evaluate exp on the same GPU as the kernel. The dot products come from CPU window replay.
    gate = gate.to("cuda", dtype=torch.float32).clamp(max=limit)
    up = up.to("cuda", dtype=torch.float32).clamp(-limit, limit)
    return ((gate / (1 + (-gate).exp())) * up).bfloat16().cpu()


def dot_radius(dot, magnitude):
    # The fixtures have exact binary products. A larger absolute sum requires both signs.
    return torch.where(magnitude > dot.abs(), (2e-6 * magnitude).clamp_min(1e-5), 0.)


def projection_reference(dot, magnitude, sa, sw, *, limit=None, weight=1.):
    scaled = (dot * sa) * sw
    want = ((scaled[0] * weight).bfloat16() if limit is None else
            reference_swiglu(*scaled.bfloat16(), limit))
    if magnitude is None:
        return (want,)
    radius = dot_radius(dot, magnitude)
    ends = (torch.stack((dot - radius, dot + radius)) * sa) * sw
    if limit is None:
        bounds = (ends[:, 0] * weight).bfloat16()
    else:
        # Bound numerator, positive denominator and up independently across the two endpoints.
        ends = ends.bfloat16().cuda().float()
        gate = ends[:, 0].clamp(max=limit)
        up = ends[:, 1].clamp(-limit, limit)
        bounds = ((gate[:, None, None] / (1 + (-gate[None, :, None]).exp())) * up[None, None, :])
        bounds = bounds.flatten(0, 2).bfloat16().cpu()
    return want, bounds.amin(0), bounds.amax(0)


def check_projection(got, want, *bounds):
    got = got.cpu()
    if not bounds:
        assert torch.equal(got, want)
        return
    lo, hi = bounds
    exact = got.view(torch.int16) == want.view(torch.int16)
    assert (exact | ((lo < hi) & (got >= lo) & (got <= hi))).all()


def test_cancelling_wmma_residual():
    dot = torch.tensor([[0., 0., 32.]])
    magnitude = torch.tensor([[2., 32., 32.]])
    radius = dot_radius(dot, magnitude)
    torch.testing.assert_close(radius, torch.tensor([[1e-5, 64e-6, 0.]]), rtol=0, atol=0)
    residual = torch.tensor([-2.**-24, 2.**-23, 32.]).bfloat16()
    reference = projection_reference(dot, magnitude, 1., 1.)
    check_projection(residual, *reference)
    with pytest.raises(AssertionError):
        check_projection(residual, *projection_reference(dot, None, 1., 1.))
    for idx in range(3):
        bad = residual.clone()
        bad[idx] = torch.nextafter(reference[-1][idx], torch.tensor(float("inf"), dtype=torch.bfloat16))
        with pytest.raises(AssertionError):
            check_projection(bad, *reference)


@pytest.mark.parametrize("counts,down,gate", [
    ([16] * 8, 16, 16), ([0] * 4 + [32] * 4, 32, 32), ([0] * 6 + [64] * 2, 64, 32),
    ([0, 0, 65, 0, 0, 0, 0, 0], 64, 32),
])
def test_route_width_uses_live_expert_counts(monkeypatch, counts, down, gate):
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import repack_codes

    ids = torch.repeat_interleave(torch.arange(8), torch.tensor(counts))[:, None]
    routing = rd.route(ids, torch.ones_like(ids).float(), 8)
    calls = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=lambda *args: calls.append(args)))
    for p, group, width in ((1, "down", down), (2, "gate_up", gate)):
        w = repack_codes(torch.zeros(8, p, 1, 16, dtype=torch.uint8), (1,) * 16,
                         projection_group=group, window_bits=10)
        rd.forward(w, torch.zeros(1024, dtype=torch.uint8), torch.ones(8, p, 1),
                   torch.zeros(ids.numel(), 16, dtype=torch.uint8), torch.ones(ids.numel()), routing=routing)
        assert calls[-1][-1] == width
        tiles = torch.tensor([0, *((n + width - 1) // width for n in counts)])
        assert torch.equal(calls[-1][2][2], tiles.cumsum(0))


@pytest.mark.parametrize("bad", [-1, 8])
def test_route_rejects_bad_expert_id(bad):
    from tessera import rdna_regdirect as rd
    with pytest.raises(GrammarError, match="expert_ids.*8"):
        rd.route(torch.tensor([[7, bad]]), torch.ones(1, 2), 8)


@pytest.mark.parametrize("field", ["x", "a_scale", "w_scale", "routed", "shared"])
def test_dtype_refusal_precedes_jit(monkeypatch, field):
    from tessera import rdna_regdirect as rd
    monkeypatch.setattr(rd, "_extension", lambda _: pytest.fail("JIT before dtype validation"))
    with pytest.raises(GrammarError, match=field):
        if field in ("routed", "shared"):
            rd.token_sum(torch.ones(1, 1, dtype=torch.float32 if field == "routed" else torch.bfloat16), 1,
                         shared=torch.ones(1, 1) if field == "shared" else None)
        else:
            rd.forward(None, None, torch.ones(1, dtype=torch.int32 if field == "w_scale" else torch.float32),
                       torch.ones(1, 16, dtype=torch.float32 if field == "x" else torch.uint8),
                       torch.ones(1, dtype=torch.int32 if field == "a_scale" else torch.float32))


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_wheel_entry_points_on_rdna():
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes

    arch = rd.rdna_quant.probed_platform_token(0, torch)
    if arch not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    rows, m, top = 79, 17, 2
    a = torch.arange(m * 32).reshape(m, 32).remainder(7).sub(3).to(torch.float8_e4m3fn)
    sa = 0.15 + torch.arange(m) * 0.02
    ids = torch.tensor([[2, 0] if i % 3 else [0, 0] for i in range(m)])
    weight = (torch.arange(m * top).reshape(m, top) + 1) / 37
    index = rd.route(ids.cuda(), weight.cuda(), 4)
    order = torch.argsort(ids.flatten(), stable=True)
    palette = torch.tensor([0.25, -0.5, 1., -1.5, 2.]).to(torch.float8_e4m3fn).view(torch.uint8)
    for p, group in [(1, "down"), (2, "gate_up")]:
        window = 12 if p == 1 else 14
        tab = palette.repeat((2**window + 4) // 5)[:2**window]
        cases = [sample(r, p, rows, window) for r in [(1, 4), (8, 2), (6, 3), (5, 7)]]
        bodies, starts, _, rates = zip(*cases)
        fw = repack_codes(torch.stack(bodies), rates, projection_group=group, window_bits=window, start_state=torch.stack(starts))
        gpu, t = fw.to("cuda"), tab.cuda()
        decoded = decode_rdna_fragment(fw, tab)
        assert torch.equal(rd.dump(gpu, t.expand(4, p, -1)).cpu(), decoded)
        w = decoded.view(torch.float8_e4m3fn).float()
        sw = 0.7 + torch.arange(4 * p * rows).reshape(4, p, rows) * 0.017
        y = rd.forward(gpu, t, sw.cuda(), a.cuda(), sa.cuda(), routing=index, a_row_mode=0, limit=1.73)
        flat = order if p == 2 else torch.arange(m * top)
        experts, tokens = ids.flatten()[flat], flat // top
        act = a.float()[tokens, :, None]
        mat = w[experts]
        dot = (mat @ act[:, None]).squeeze(-1).transpose(0, 1)
        mag = (mat.abs() @ act.abs()[:, None]).squeeze(-1).transpose(0, 1) if arch == "gfx1151" else None
        reference = projection_reference(dot, mag, sa[tokens, None], sw[experts].transpose(0, 1),
                                         limit=1.73 if p == 2 else None, weight=weight.flatten()[flat, None])
        check_projection(y, *reference)
        assert rd.forward(gpu, t, sw.cuda(), a.cuda()[:0], sa.cuda()[:0],
                          routing=rd.route(ids.cuda()[:0], weight.cuda()[:0], 4), a_row_mode=0).shape == (0, rows)
        if p == 1:
            # The route sum must reproduce the actual BF16 inputs exactly on both targets.
            total = y.cpu().reshape(m, top, rows).float().sum(1).bfloat16()
            assert torch.equal(rd.token_sum(y, top).cpu(), total)
            shared = torch.linspace(-2, 2, m * rows).reshape(m, rows).bfloat16()
            assert torch.equal(rd.token_sum_shared(y, shared.cuda(), top).cpu(), total + shared)
    tab = tab[:4096]
    dense, state, _, rates = sample((3, 4), 1, rows, 12)
    one = repack_codes(dense, rates, projection_group="down", window_bits=12, start_state=state)
    scale = torch.ones(1, 1, rows, device="cuda")
    actual = rd.forward(one.to("cuda"), tab.cuda(), scale, a.cuda(), sa.cuda())
    w = decode_rdna_fragment(one, tab)[0, 0].view(torch.float8_e4m3fn).float()
    mag = (a.float().abs() @ w.T.abs())[None] if arch == "gfx1151" else None
    check_projection(actual, *projection_reference((a.float() @ w.T)[None], mag, sa[:, None], 1.))

    tokens = 16 * 257
    ids = (torch.arange(tokens) % 2).reshape(-1, 1)
    index = rd.route(ids.cuda(), torch.ones_like(ids, dtype=torch.float32).cuda(), 2)
    wire = repack_codes(torch.zeros(2, 2, 65, 16, dtype=torch.uint8), [1] * 16,
                        projection_group="gate_up", window_bits=10).to("cuda")
    tables = torch.tensor([0.5, 1.]).to(torch.float8_e4m3fn).view(torch.uint8)
    tables = tables[:, None, None].expand(2, 1, 1024).contiguous()
    x = (torch.arange(tokens) % 3).float()[:, None].repeat(1, 16)
    x[17, 0] = float("nan")
    dots = (x.sum(1) * tables[:, 0, 0].view(torch.float8_e4m3fn).float()[ids[:, 0]]).bfloat16().float()
    order = ids[:, 0].argsort(stable=True)
    for limit in (1.5, float("inf")):
        result = rd.forward(wire, tables.cuda(), torch.ones(2, 2, 65, device="cuda"),
                            x.to(torch.float8_e4m3fn).cuda(), torch.ones(tokens, device="cuda"),
                            routing=index, limit=limit)
        expected = reference_swiglu(dots, dots, limit)[order]
        torch.testing.assert_close(result.cpu(), expected[:, None].expand(-1, 65), atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires a ROCm device")
def test_dense_split_k_matches_one_slice_and_window_replay():
    from torch.utils._python_dispatch import TorchDispatchMode
    from tessera import rdna_regdirect as rd
    from tessera.rdna_fragment_wire import decode_rdna_fragment, repack_codes

    arch = rd.rdna_quant.probed_platform_token(0, torch)
    if arch not in rd.rdna_quant.SUPPORTED_RDNA_ARCHS:
        pytest.skip("requires gfx1151 or gfx1201")
    class RecordPartials(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            out = op(*args, **(kwargs or {}))
            if op == torch.ops.aten.empty.memory_format and out.ndim == 4 and out.dtype == torch.float32:
                partials.append(out)
            return out

    steps = (8, 1, 3, 4, 2, 7, 5, 6) * 16 + (1, 4, 8)
    k, n = 16 * len(steps), 67
    # A contiguous view with a one-byte offset exercises the direct-load alignment boundary.
    xbytes = torch.empty(65 * k + 1, dtype=torch.uint8, device="cuda")[1:].view(65, k)
    x = torch.arange(65 * k).reshape(65, k) % 5 - 2
    # One nonzero K term keeps this row exact even when other rows cancel.
    x[0].zero_()
    x[0, 0] = 1
    x = x.to(torch.float8_e4m3fn)
    xbytes.copy_(x.view(torch.uint8))
    sa = torch.linspace(.125, .25, 65)
    for p, group in ((1, "down"), (2, "gate_up")):
        codes, start, _, rates = sample(steps, p, n, 14)
        fw = repack_codes(codes, rates, projection_group=group, window_bits=14, start_state=start)
        tables = ((torch.arange(p * 2**14).reshape(p, -1) % 7 - 3) * .5).to(torch.float8_e4m3fn).view(torch.uint8)
        w = decode_rdna_fragment(fw, tables)[0].view(torch.float8_e4m3fn).float()
        wire = fw.to("cuda")
        table = torch.empty(tables.numel() + 1, device="cuda", dtype=torch.uint8)[1:].view_as(tables)
        table.copy_(tables)
        sw = torch.linspace(.25, 1., p * n).reshape(1, p, n)
        mat = w.transpose(1, 2)
        mag = x.float().abs() @ mat.abs() if arch == "gfx1151" else None
        reference = projection_reference(x.float() @ mat, mag, sa[:, None], sw[0, :, None, :],
                                         limit=float("inf") if p == 2 else None)
        single = rd.forward(wire, table, sw.cuda(), xbytes, sa.cuda())
        check_projection(single, *reference)
        for m in (1, 2, 4, 8, 16, 17, 32, 33, 64, 65):
            args = (wire, table, sw.cuda(), xbytes[:m], sa[:m].cuda())
            partials = []
            with RecordPartials():
                dense = rd.forward(*args)
            if m <= 32:
                scratch, = partials
                splits = 16 if m <= 8 else 4
                assert scratch.shape == (splits, p, m, n)
                perm = fw.kperm[0].long()
                for i in range(splits):
                    groups = perm[i * len(perm) // splits:(i + 1) * len(perm) // splits]
                    cols = (groups[:, None] * 16 + torch.arange(16)).flatten()
                    act, mat_slice = x.float()[:m, cols], w[:, :, cols].transpose(1, 2)
                    want, got = act @ mat_slice, scratch[i].cpu()
                    if arch == "gfx1151":
                        radius = dot_radius(want, act.abs() @ mat_slice.abs())
                        assert ((got - want).abs() <= radius).all()
                    else:
                        assert torch.equal(got, want)
            else:
                assert not partials
            ids = torch.zeros(m, 1, device="cuda", dtype=torch.int32)
            routed = rd.forward(*args, routing=rd.route(ids, torch.ones_like(ids).float(), 1),
                                a_row_mode=0, mul_weight=False)
            if arch == "gfx1201":
                assert torch.equal(routed, single[:m])
                assert torch.equal(dense, single[:m])
            for result in (dense, routed):
                check_projection(result, *(v[:m] for v in reference))
