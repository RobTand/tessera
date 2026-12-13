"""Check the RDNA reader on CPU and the public window operations on HIP."""
from functools import partial
from math import exp
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from _rdna_wmma_bounds import negative_zero_mask, wmma_bounds

ROOT = Path(__file__).resolve().parents[1]


def test_host_reader_and_lds(tmp_path):
    driver = ROOT / "tests/csrc/test_rdna_window.hip"
    reader = ROOT / "src/tessera/serving/csrc/rdna_window_reader.cuh"
    wmma = ROOT / "src/tessera/serving/csrc/rdna_wmma.cuh"
    binary = tmp_path / "reader"
    deps = tmp_path / "deps"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-x", "c++",
                    "-MMD", "-MF", str(deps), "-I", str(reader.parent), str(driver), "-o", str(binary)], check=True)
    assert set(deps.read_text().replace("\\\n", "").split()[1:]) == set(map(str, (driver, reader, wmma)))
    subprocess.run([str(binary)], check=True)


def test_price_of_tile_history_and_shared_tables():
    from tessera.rdna_window import EXPERT_BYTES, resident_bytes

    rates = (2, 3, 4, 7) * 8
    for family, rows, table_width in (("TESSERA_BF16_K1", 516, 2), ("TESSERA_E4M3_K1", 516, 1),
                                      ("TESSERA_E2M1_K2", 1028, 1)):
        body = 2 * sum(512 * r // 8 for r in rates)
        scale = 16 + rows if family == "TESSERA_E2M1_K2" else 4 * rows
        base = body + 2 * 33 * 4 + scale
        for bits in range(10, 15):
            table = (1 << bits) * table_width
            assert resident_bytes(family, rows, rates, bits) == base + table
            assert resident_bytes(family, rows, rates, bits, has_init=True) == base + table + 128
            assert resident_bytes(family, rows, rates, bits, tile_seeds=True) == base + table + 256
            assert resident_bytes(family, rows, rates, bits, shared_table=True) == base
            assert resident_bytes(family, rows, rates, bits, descriptors=256) == base + table + 256 * EXPERT_BYTES
    for stack in (dict(routed=True), dict(descriptors=1)):
        with pytest.raises(ValueError, match="rate"):
            resident_bytes("TESSERA_BF16_K1", 516, (9,) * 16, 12, **stack)
    with pytest.raises(ValueError, match="descriptors"):
        resident_bytes("TESSERA_BF16_K1", 516, rates, 12, descriptors=-1)
    # The compiler holds the size of one descriptor equal to the priced constant.
    source = (ROOT / "src/tessera/serving/csrc/rdna_window.cu").read_text()
    assert f"static_assert(sizeof(Expert) == {EXPERT_BYTES}," in source


@pytest.mark.parametrize("platform,retained,reason", [
    ("cpu", False, "ROCm"), ("gfx90a", False, "gfx90a"), ("gfx1200", False, "gfx1200"),
    ("gfx1201", True, "tessera_rdna_window: TESSERA_LOAD_BUILT"),
])
def test_refuse_before_jit(monkeypatch, platform, retained, reason):
    torch = pytest.importorskip("torch")
    from tessera import rdna_window as window

    if retained:
        monkeypatch.setenv("TESSERA_LOAD_BUILT", "")
    monkeypatch.setattr(torch.version, "hip", None if platform == "cpu" else "7")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName=platform))
    monkeypatch.setattr(window, "_load", lambda *args: pytest.fail("entered JIT"))
    x = SimpleNamespace(is_cuda=platform != "cpu", device=torch.device("cpu" if platform == "cpu" else "cuda:0"))
    with pytest.raises((ValueError, RuntimeError), match=reason):
        window.token_sum(x, 2)


def _window_history(rows, col, bits):
    import torch

    rates = tuple(3 if i % 2 else 4 for i in range(len(col)))
    codes = (3 * torch.arange(rows)[:, None] + col + 1) % 8
    initial = (col * 13 + 5).int()
    state, shifts = initial.long(), torch.tensor(rates)
    states = []
    for row in codes:
        state = ((state << shifts) | row) % (1 << bits)
        states.append(state)
    return codes, rates, initial, torch.stack(states)


def test_window_signed_zero_bounds():
    torch = pytest.importorskip("torch")
    x = torch.eye(32)[:1]
    weight = torch.ones(3, 32)
    weight[0, 1] = -1
    weight[2] = -1
    dot = torch.tensor([[1., 1., -1.]])
    assert torch.equal(_window_bounds("gfx1201", x, weight), dot.expand(2, -1, -1))
    bounds = _window_bounds("gfx1151", x, weight)
    for row, end in zip(bounds, (-float("inf"), float("inf"))):
        assert torch.equal(row[0, ::2], torch.nextafter(dot[0, ::2], torch.tensor(end)))
        assert row[0, 1] == dot[0, 1]


def _window_bounds(arch, x, weight, a_scale=1., channel=1.):
    import torch

    dot = x @ weight.T
    endpoints = wmma_bounds(arch, dot, x.abs() @ weight.abs().T, negative_zero_mask(x, weight.T), x.shape[-1])
    return torch.stack(endpoints) * a_scale * channel


def _check_bounds(actual, bounds):
    import torch

    low, high = bounds.bfloat16().aminmax(dim=0)
    assert actual.shape == low.shape and actual.dtype == low.dtype
    if torch.equal(low, high):
        assert torch.equal(actual, low)
    else:
        assert ((low <= actual) & (actual <= high)).all()


def _swiglu_bounds(bounds, limit):
    import torch

    values = bounds.bfloat16().float()
    gates, ups = values.clamp(max=limit), values.clamp(-limit, limit)
    # The denominator decreases with the gate. Equal gate and up weights give a nonnegative product.
    corners = [g / (1 + (-h).exp()) * u for g in gates for h in gates for u in ups]
    return torch.stack(corners).clamp_min(0)


def _token_sum(routed):
    # The fixture has two routes per token. The kernel rounds their sum before adding shared.
    return (routed[::2].float() + routed[1::2].float()).bfloat16()


def test_window_cancellation_bounds():
    torch = pytest.importorskip("torch")
    col = torch.arange(32)
    x = ((2 + col) % 4).float()[None]
    _, _, _, idx = _window_history(1, col, 10)
    first = (idx[0] % 11 - 5).float()
    weight = torch.stack((first, first.abs(), torch.zeros_like(first)))
    for scale in (1., 1.5):
        # Window output [2, 0] has zero dot, mass 110 and two WMMA groups.
        residual = -9 * 2.**-24 * scale
        outside = 3 * 110 * 2.**-22 * scale
        observed = torch.tensor([[residual, 110 * scale, 0.]]).bfloat16()
        exact = _window_bounds("gfx1201", x, weight, scale)
        _check_bounds(torch.tensor([[0., 110 * scale, 0.]]).bfloat16(), exact)
        with pytest.raises(AssertionError):
            _check_bounds(observed, exact)
        bounds = _window_bounds("gfx1151", x, weight, scale)
        _check_bounds(observed, bounds)
        _check_bounds(observed[:0], bounds[:, :0])
        # Value halfway between the shared two-atom bound and the old three-atom bound.
        gap = torch.tensor(5 * 110 * 2.**-23 * scale).bfloat16()
        assert bounds[1, 0, 0].bfloat16() < gap
        assert bounds[0, 0, 0].bfloat16() > -gap
        assert bounds[:, 0, 1].tolist() == [110 * scale, 110 * scale]
        assert bounds[:, 0, 2].tolist() == [0., 0.]
        for column, invalid in [(0, -2 * outside), (0, 2 * outside), (1, 111 * scale), (2, residual)]:
            bad = observed.clone()
            bad[0, column] = invalid
            with pytest.raises(AssertionError):
                _check_bounds(bad, bounds)

        for limit, positive in [(2., 4 / (1 + exp(-2.))), (float("inf"), (110 * scale)**2)]:
            fused = _swiglu_bounds(bounds, limit)
            want = torch.tensor([[residual**2 / 2, positive, 0.]]).bfloat16()
            _check_bounds(want, fused)
            for invalid in (-want[0, 0].item(), outside**2):
                want[0, 0] = invalid
                with pytest.raises(AssertionError):
                    _check_bounds(want, fused)
        rw = torch.tensor([[.5], [-.25]])
        routed = (observed.float() * rw).bfloat16()
        _check_bounds(routed, bounds * rw)
        total = _token_sum(routed)
        assert total[0, 0].item() == residual / 4
        assert (total + observed)[0, 0].item() == 1.25 * residual
    halfway = torch.tensor([[1.], [2.**-8]]).bfloat16()
    assert (_token_sum(halfway) - 1).item() == 0.


@pytest.mark.parametrize("family", ["TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"])
def test_public_operations_on_rdna(family):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w
    from window_pack_reference import pack_bitstream

    n, k, bits = 20, 32, 10
    pair = family == "TESSERA_E2M1_K2"
    col = torch.arange(k)
    codes, rates, initial, idx = _window_history(n // (2 if pair else 1), col, bits)
    rep = pack_bitstream(codes, rates)
    values = (torch.arange(1 << bits) % 11 - 5).float()
    channel = (1 + torch.arange(n) % 3).float()
    common = dict(rep=rep, rows=n, cols=k, window_bits=bits, initial_state=initial, row_offset=2)
    if pair:
        table = ((torch.arange(1 << bits) % 3 + 1) * 16 + torch.arange(1 << bits) % 4 + 2).byte()
        lut = torch.arange(16).add(48).byte()
        plane = torch.arange(k // 16 * n // 2).mul(7).byte().reshape(k // 16, n // 2)
        unit = SimpleNamespace(**common, arity=2, half=16, codes=table, scale_plane=plane,
                               scale_lut=lut, global_scale=2.)
        mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        weight = torch.stack((mag[(table[idx] >> 4).long()], mag[(table[idx] & 15).long()]), 1).reshape(n, k)
        scale_codes = torch.stack((plane >> 4, plane & 15), -1).reshape(k // 16, n).T
        weight *= lut.view(torch.float8_e4m3fn).float()[scale_codes.long()].repeat_interleave(16, 1)
    else:
        native = torch.arange(11).sub(5).float().to(torch.float8_e4m3fn).view(torch.uint8)
        unit = SimpleNamespace(**common, family="value" if family == "TESSERA_BF16_K1" else "e4m3",
                               scale=channel, table=values.bfloat16(), native=native,
                               codes_of_state=(torch.arange(1 << bits) % 11).byte())
        weight = values[idx]
    for obj in (unit, rep):
        for name, tensor in vars(obj).items():
            if torch.is_tensor(tensor):
                setattr(obj, name, tensor.cuda())
    table = unit.codes if pair else unit.table if unit.family == "value" else unit.native[unit.codes_of_state.long()]
    window = w.prepare_window(unit, table=table)
    seeded = w.prepare_window(unit, table=table, tile_seeds=unit.initial_state.reshape(1, k).clone())
    assert w.prepared_bytes(window) == w.resident_bytes(family, n, rates, bits, has_init=True)
    assert w.prepared_bytes(seeded) == w.resident_bytes(family, n, rates, bits, tile_seeds=True)
    assert w.prepared_bytes(window, seeded) == w.prepared_bytes(window) + w.prepared_bytes(seeded) - table.nbytes
    # Compact intake can return a contiguous slice of a larger scratch allocation.
    original = rep.words
    scratch = original.new_empty(original.numel() + k)
    rep.words = scratch[k:].copy_(original)
    cut = w.prepare_window(unit, table=table)
    rep.words = original
    backing = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in cut._native.tensors()}
    assert sum(backing.values()) == w.resident_bytes(family, n, rates, bits, has_init=True)
    larger_table = torch.cat((table, table[:16]))
    compact = w.prepare_window(unit, table=larger_table[:table.numel()])
    assert compact.table.untyped_storage().nbytes() == table.nbytes
    assert w.prepare_window(unit, table=compact.table).table.data_ptr() == compact.table.data_ptr()
    input_global = 4. if pair else 1.
    pairs = w.prepare_experts([window] * 3, [window] * 3, input_global=input_global)
    downs = w.prepare_experts([window] * 3, input_global=input_global)
    # Each stack adds one descriptor for each of its three experts to the planes of the window that they share.
    assert w.prepared_bytes(window, pairs, downs) == w.resident_bytes(family, n, rates, bits, has_init=True,
                                                                      descriptors=6)
    for m in (*range(10), 17, 33):
        rows = torch.arange(m)[:, None]
        a = (rows + col) % 4
        if pair:
            q = (a[:, ::2] | a[:, 1::2] << 4).byte()
            scales = (0x30 + 8 * ((rows + torch.arange(k // 16)) % 3)).byte()
            real = mag[a] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1) * .5
        elif family == "TESSERA_E4M3_K1":
            q = a.to(torch.float8_e4m3fn)
            scales = ((rows % 3 + 1) * .5).float()
            real = a.float()
        else:
            q, scales, real = a.bfloat16(), None, a.float()
        args = dict(a_scale=scales.cuda() if scales is not None else None)
        q = q.cuda()
        bounds = _window_bounds(arch, real, weight, scales if family == "TESSERA_E4M3_K1" else 1.,
                                1. if pair else channel)
        with torch.cuda.stream(torch.cuda.Stream()):
            torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
            dense = w.dense(q, window, input_global=input_global, **args)
            shared = dense.cpu()
            _check_bounds(shared, bounds)
            if pair:
                _check_bounds(w.dense(q, seeded, a4_mode="folded", input_global=input_global, **args).cpu(), bounds)
            ids = ((rows % 2) * 2).expand(m, 2).contiguous()
            routes = w.route_plan(ids.cuda(), 3)
            flat = w.routed_gate_up(q, pairs, routes, fused=False, **args)
            want = bounds.repeat_interleave(2, 1)
            _check_bounds(flat.cpu(), torch.cat((want, want), -1))
            order = torch.argsort(ids.flatten(), stable=True)
            for limit in (2., float("inf")):
                fused = w.routed_gate_up(q, pairs, routes, limit=limit, **args)
                _check_bounds(fused.cpu(), _swiglu_bounds(want[:, order], limit))
            rw = torch.tensor([.5, -.25]).expand(m, 2).contiguous()
            down_args = dict(args)
            if scales is not None:
                down_args["a_scale"] = scales.repeat_interleave(2, 0)[order].cuda()
            down_x = q.view(torch.uint8) if q.dtype == torch.float8_e4m3fn else q
            flat_x = down_x.repeat_interleave(2, 0)
            flat_args = dict(args)
            if scales is not None:
                flat_args["a_scale"] = scales.repeat_interleave(2, 0).cuda()
            flat_down = w.routed_down(flat_x.view(q.dtype), downs, routes, sorted_input=False,
                                      route_weight=rw.cuda(), **flat_args)
            down_x = flat_x[order.cuda()].view(q.dtype)
            down = w.routed_down(down_x, downs, routes, route_weight=rw.cuda(), **down_args)
            routed = want * rw.reshape(-1, 1)
            _check_bounds(flat_down.cpu(), routed)
            slots = down.cpu()
            _check_bounds(slots, routed)
            total = _token_sum(slots)
            assert torch.equal(w.token_sum(down, 2).cpu(), total)
            assert torch.equal(w.token_sum_shared(down, 2, dense).cpu(), total + shared)

    # The same four K parts expose changes to the pairwise FP32 sum.
    wide, depth = 2112, 512
    tiles = (wide + (1024 if pair else 512) - 1) // (1024 if pair else 512)
    words = torch.zeros(tiles * depth * 16, dtype=torch.int32, device="cuda")
    rep = SimpleNamespace(word_layout="legacy", words=words, perm=torch.arange(depth, dtype=torch.int32, device="cuda"),
                          runs=torch.tensor([[1, 0, depth, 0]], dtype=torch.int32, device="cuda"))
    common = dict(rep=rep, rows=wide, cols=depth, initial_state=None, row_offset=0, window_bits=10)
    if pair:
        fixed = SimpleNamespace(**common, arity=2, half=16, codes=words.new_full((1024,), 0x22).byte(),
                                scale_plane=words.new_zeros((depth // 16, wide // 2)).byte(),
                                scale_lut=words.new_full((16,), 0x38).byte(), global_scale=1.)
    else:
        fixed = SimpleNamespace(**common, family=unit.family, scale=words.new_ones((wide,)).float(),
                                table=words.new_ones((1024,)).bfloat16(), native=words.new_full((1,), 0x38).byte(),
                                codes_of_state=words.new_zeros((1024,)).byte())
    prepared = w.prepare_window(fixed)
    if pair:
        fixed.codes.fill_(0x44)
    elif family == "TESSERA_BF16_K1":
        fixed.table.fill_(2.)
    else:
        fixed.native.fill_(0x40)
    doubled = w.prepare_window(fixed)
    pairs = w.prepare_experts([prepared, doubled], [doubled, prepared])
    for m in (1, 65, 193):
        if pair:
            raw = words.new_zeros((m, depth // 2)).byte()
            raw[:, ::64] = raw.new_tensor([7, 1, 15, 0])
            params = dict(a_scale=words.new_full((m, depth // 16), 0x38).byte())
            expected = .5
        else:
            raw = words.new_zeros((m, depth)).float()
            if family == "TESSERA_BF16_K1":
                raw[:, ::128] = raw.new_tensor([2**24, 1., 1., -2**24])
                raw, params, expected = raw.bfloat16(), {}, 1.
            else:
                raw[:, ::128] = raw.new_tensor([448., 2**-9, -448., 0.])
                raw = raw.to(torch.float8_e4m3fn)
                params, expected = dict(a_scale=words.new_ones((m,)).float()), 2**-9
        routed = raw.clone()
        routed.view(torch.uint8)[1::2].zero_()
        for mode in (("grouped", "folded") if pair else ("grouped",)):
            assert torch.all(w.dense(raw, prepared, a4_mode=mode, **params) == expected)
            # At N=2112, the four paired partials fit for 2 and 130 slots.
            # The 386-slot plan exceeds 16 MiB and puts all four K parts in one slice.
            ids = (torch.arange(m)[:, None] + torch.arange(2)) % 2
            routes = w.route_plan(ids.cuda(), 2)
            slot = ids.flatten()
            value = (torch.arange(m) % 2 == 0).repeat_interleave(2) * expected
            gate = (1 + slot) * value
            up = (2 - slot) * value
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            flat = w.routed_gate_up(routed, pairs, routes, fused=False, a4_mode=mode, **params).cpu()
            peak = torch.cuda.max_memory_allocated() - before
            slice_bytes = 2 * slot.numel() * wide * 4
            if m == 193:
                assert flat.nbytes + slice_bytes <= peak < flat.nbytes + 2 * slice_bytes
            else:
                assert peak >= flat.nbytes + 4 * slice_bytes
            assert torch.all(flat[:, :wide] == gate[:, None])
            assert torch.all(flat[:, wide:] == up[:, None])
            order = slot.argsort(stable=True)
            act = (torch.nn.functional.silu(gate) * up).bfloat16()[order]
            fused = w.routed_gate_up(routed, pairs, routes, a4_mode=mode, **params).cpu()
            assert torch.all(fused == act[:, None])

    if family == "TESSERA_BF16_K1":
        from tessera.alphabet import BF16_GRID
        from tessera.compact_prep import prepare_window_compact
        from tessera.decode import materialize_bf16
        from tessera.export import encode_linear_planes
        from tessera.unit_artifact import parse_compact_wire, parse_unit_artifact

        source = torch.randn(32, 32, generator=torch.Generator().manual_seed(1861))
        exported, _, _ = encode_linear_planes(source, grid=BF16_GRID, q256=896, name="weight", verify=False)
        parsed = parse_unit_artifact(exported.blob, device="cpu")
        values, channel = materialize_bf16(parsed.unit, parsed.forests, parsed.code)
        compact = prepare_window_compact(parse_compact_wire(exported.blob), scratch={})
        prepared = w.prepare_window(compact)
        compact.rep.words.zero_()
        x = torch.eye(compact.cols, device="cuda", dtype=torch.bfloat16)
        _check_bounds(w.dense(x, prepared).cpu(), _window_bounds(arch, x.cpu().float(), values.float(), 1., channel))


@pytest.fixture(scope="module")
def host_prepare(tmp_path_factory):
    """Load the production ATen preparation code with the CPU torch libraries."""
    import importlib.util
    import sysconfig

    torch = pytest.importorskip("torch")
    from torch.utils.cpp_extension import include_paths, library_paths

    library, = library_paths()
    driver = ROOT / "tests/csrc/rdna_window_prepare.cpp"
    header = ROOT / "src/tessera/serving/csrc/rdna_window_prepare.cuh"
    binary = tmp_path_factory.mktemp("prepare") / "rdna_window_host.so"
    includes = [header.parent, sysconfig.get_path("include"), *include_paths()]
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-shared", "-fPIC", "-O0", "-g0",
                    *(f"-I{path}" for path in includes), str(driver), f"-L{library}", f"-Wl,-rpath,{library}",
                    "-ltorch_python", "-ltorch_cpu", "-lc10", "-o", str(binary)], check=True)
    spec = importlib.util.spec_from_file_location("rdna_window_host", binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def compact_unit(monkeypatch, host_prepare):
    import torch
    from tessera import rdna_window
    from window_pack_reference import pack_bitstream

    monkeypatch.setattr(rdna_window, "_extension", lambda *_: host_prepare)
    rows, cols = 1028, 16
    rates = (2, 4, 1, 3) * 4
    body = (torch.arange(rows)[:, None] + torch.arange(cols)) % (1 << torch.tensor(rates))
    rep = pack_bitstream(body, rates)
    return SimpleNamespace(rep=rep, family="value", rows=rows, cols=cols, window_bits=10,
                           table=torch.arange(1024).bfloat16(), scale=torch.ones(rows),
                           initial_state=torch.arange(1, cols + 1).int(), row_offset=4)


def test_exact_size_scratch_is_owned(compact_unit):
    import torch
    from tessera.rdna_window import prepare_window

    unit = compact_unit
    assert unit.rep.words.untyped_storage().nbytes() == unit.rep.words.nbytes
    window = prepare_window(unit)
    captured = window._native.tensors()
    before = [t.clone() for t in captured]
    for t in (unit.rep.words, unit.scale, unit.table, unit.initial_state):
        t.zero_()
    prepare_window(unit)
    for plane, old in zip(captured, before):
        assert torch.equal(plane, old), "prepare_window retained mutable compact input"


def test_shared_table_checks_all_bytes(compact_unit):
    import torch
    from tessera.errors import GrammarError
    from tessera.rdna_window import prepare_window

    unit = compact_unit
    unit.table[-2] = float("nan")
    shared = unit.table.clone()
    assert prepare_window(unit, table=shared).table.data_ptr() == shared.data_ptr()
    shared.view(torch.int16)[-1] ^= 1
    with pytest.raises(GrammarError, match="table"):
        prepare_window(unit, table=shared)
    shared.copy_(unit.table)
    shared[0] = -0.
    with pytest.raises(GrammarError, match="table"):
        prepare_window(unit, table=shared)


def test_window_keeps_its_planes_when_a_caller_replaces_them(compact_unit):
    """#3021: a dense launch reads raw addresses, so a caller must not move or release a plane."""
    import torch
    from tessera.rdna_window import prepare_window

    shared = compact_unit.table.clone()
    window = prepare_window(compact_unit, table=shared)
    held = [(plane.data_ptr(), plane.clone()) for plane in window._native.tensors()]
    assert window.table.data_ptr() == shared.data_ptr() == held[2][0]
    # The caller replaces the table that it shares, then each plane that the window returns.
    shared.set_(torch.zeros_like(shared))
    for plane in window._native.tensors():
        plane.set_(torch.zeros_like(plane))
    assert window.table.data_ptr() == held[2][0]
    for plane, (address, words) in zip(window._native.tensors(), held, strict=True):
        assert plane.data_ptr() == address and torch.equal(plane, words)
        # A resize moves the bytes of a storage, so the window refuses it.
        with pytest.raises(RuntimeError, match="not resizable"):
            plane.untyped_storage().resize_(2 * plane.nbytes)


@pytest.mark.parametrize("tile", [0, 1, 2])
def test_tile_seeds_match_wire_history(compact_unit, tile):
    import torch
    from tessera.errors import GrammarError
    from tessera.rdna_window import prepare_window

    unit = compact_unit
    rep = unit.rep
    tiles = rep.words.reshape(3, rep.tile_words)
    seeds = torch.zeros((3, unit.cols), dtype=torch.int32)
    seeds[0] = unit.initial_state
    offset = 0
    for col in rep.perm.tolist():
        offset += 16 * rep.rates[col]
        seeds[1:, col] = tiles[:-1, offset - 1]
    valid = prepare_window(unit, tile_seeds=seeds)
    saved = seeds.clone()
    seeds[tile, -1] ^= 1
    with pytest.raises(GrammarError, match="tile_seeds"):
        prepare_window(unit, tile_seeds=seeds)
    assert torch.equal(valid._native.tensors()[-1], saved)


def test_zero_start_costs_no_history(compact_unit):
    from tessera.rdna_window import prepare_window, prepared_bytes, resident_bytes

    unit = compact_unit
    unit.initial_state.zero_()
    assert prepared_bytes(prepare_window(unit)) == resident_bytes(
        "TESSERA_BF16_K1", unit.rows, unit.rep.rates, unit.window_bits)


@pytest.mark.parametrize("family", [0, 1])
def test_channel_families_refuse_input_global(monkeypatch, family):
    from tessera import rdna_window as w
    from tessera.errors import GrammarError

    monkeypatch.setattr(w, "_extension", lambda *_: SimpleNamespace(project=lambda *_: None))
    with pytest.raises(GrammarError, match="input_global"):
        w.dense(None, w.Window(family, None), input_global=2.)


@pytest.mark.parametrize("value", [0., float("nan"), -1., float("inf"), True, "1"])
def test_e2m1_input_global(monkeypatch, value):
    from tessera import rdna_window as w
    from tessera.errors import GrammarError

    monkeypatch.setenv("TESSERA_LOAD_BUILT", "")
    with pytest.raises(GrammarError, match="input_global"):
        w.dense(None, w.Window(2, None), input_global=value)


@pytest.mark.parametrize("limit", [None, float("inf"), 2.])
def test_native_swiglu_limit(monkeypatch, limit):
    pytest.importorskip("torch")
    from tessera import rdna_window as w

    monkeypatch.setattr(w, "_extension", lambda *_: SimpleNamespace(project=lambda *args: args[-3]))
    experts = w.Experts(0, None)
    assert w.routed_gate_up(None, experts, None, limit=limit) == (float("inf") if limit is None else limit)


@pytest.mark.parametrize("limit", [0., -1., -float("inf"), float("nan"), "invalid"])
def test_invalid_swiglu_limit(monkeypatch, limit):
    pytest.importorskip("torch")
    from tessera import rdna_window as w
    from tessera.errors import GrammarError

    monkeypatch.setattr(w, "_extension", lambda *_: SimpleNamespace(project=lambda *_: None))
    with pytest.raises(GrammarError, match="limit"):
        w.routed_gate_up(None, w.Experts(0, None), None, limit=limit)


def test_loader_stages_sources_and_keeps_intermediates(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tessera import rdna_window as w
    from tessera.serving import ext

    build = tmp_path / ("window" + ext.GUARDED_BUILD_SUFFIX)
    build.mkdir()
    directories, calls = [], []

    def directory(name, verbose):
        directories.append(name)
        return str(build)

    monkeypatch.setattr(cpp_extension, "_get_build_directory", directory)
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(w, "ensure_toolchain_on_path", lambda *_: None)
    monkeypatch.setattr(w, "pin_build_arch", lambda *_: None)
    w._load.cache_clear()
    try:
        w._load("gfx1201", 0)
    finally:
        w._load.cache_clear()
    call, = calls
    assert directories == [ext.guarded_build_name(call["name"])]
    workspace = Path(call["build_directory"])
    assert workspace.parent == build.parent
    assert call["sources"] == [str(workspace / "rdna_window.cu")]
    assert call.get("keep_intermediates", True) is True
    for path in (
        ROOT / "src/tessera/serving/csrc/rdna_window.cu",
        ROOT / "src/tessera/serving/csrc/rdna_window_reader.cuh",
        ROOT / "src/tessera/serving/csrc/rdna_window_prepare.cuh",
        ROOT / "src/tessera/serving/csrc/rdna_regdirect_common.cuh",
        ROOT / "src/tessera/serving/csrc/rdna_wmma.cuh",
    ):
        assert (workspace / path.name).read_bytes() == path.read_bytes()


def test_route_plan_only_schedules_active_blocks():
    torch = pytest.importorskip("torch")
    from tessera.rdna_window import route_plan

    ids = torch.tensor([[1, 3]] * 65 + [[3, 3]] * 2)
    plan = route_plan(ids, 5)
    bounds, slots = plan.offsets.tolist(), plan.flat_sorted.tolist()
    assert bounds == [0, 0, 65, 65, 134, 134]
    assert set(plan.prefixes) == {16, 32, 64}
    for block, prefix in plan.prefixes.items():
        items, prefix = [], prefix.tolist()
        for expert, (left, right) in enumerate(zip(prefix, prefix[1:])):
            for item in range(left, right):
                first = bounds[expert] + (item - left) * block
                rows = slots[first:min(first + block, bounds[expert + 1])]
                assert rows and all(ids.flatten()[slot].item() == expert for slot in rows)
                items.extend(rows)
        assert sorted(items) == list(range(ids.numel()))


@pytest.mark.parametrize("peak,down,pair", [(16, 16, 16), (17, 32, 32), (32, 32, 32), (33, 64, 32)])
def test_routed_launch_reads_route_tables_and_widest_block(monkeypatch, peak, down, pair):
    torch = pytest.importorskip("torch")
    from tessera import rdna_window as w

    calls = []
    monkeypatch.setattr(w, "_extension", lambda *_: SimpleNamespace(project=lambda *args: calls.append(args)))
    # Expert 2 has the peak. Experts 0 and 3 are empty.
    routes = w.route_plan(torch.tensor([[2]] * peak + [[1]]), 4)
    experts = w.Experts(0, object())
    w.routed_down(None, experts, routes)
    w.routed_gate_up(None, experts, routes)
    for (_, dense, stack, _, tables, width, _, top_k, *_), block in zip(calls, (down, pair), strict=True):
        assert dense is None and stack is experts._native and (width, top_k) == (block, 1)
        offsets, order, prefix = tables
        assert offsets.tolist() == [0, 0, 1, peak + 1, peak + 1]
        assert order.tolist() == [peak, *range(peak)]
        blocks = -(-peak // block)
        assert prefix.tolist() == [0, 0, 1, 1 + blocks, 1 + blocks]


@pytest.mark.parametrize("n,k", [(20, 16), (2112, 512)], ids=["single-slice", "split-k"])
def test_swiglu_clamp_preserves_nan(n, k):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w

    words = torch.zeros(((n + 511) // 512) * k * 16, dtype=torch.int32, device="cuda")
    rep = SimpleNamespace(word_layout="legacy", words=words, perm=torch.arange(k, dtype=torch.int32, device="cuda"),
                          runs=words.new_tensor([[1, 0, k, 0]]))
    unit = SimpleNamespace(rep=rep, rows=n, cols=k, window_bits=10, row_offset=0, initial_state=None,
                           family="value", table=words.new_ones((1024,)).bfloat16())
    nan = float("nan")
    unit.scale = torch.tensor([nan, 4., 4., 4.], dtype=torch.float32, device="cuda").repeat(n // 4)
    gate = w.prepare_window(unit)
    unit.scale = torch.tensor([4., nan, 4., -4.], dtype=torch.float32, device="cuda").repeat(n // 4)
    up = w.prepare_window(unit, table=gate.table)

    x = torch.full((1, k), 1. / k, dtype=torch.bfloat16, device="cuda")
    routes = w.route_plan(words.new_zeros((1, 1)), 1)
    actual = w.routed_gate_up(x, w.prepare_experts([gate], [up]), routes, limit=2.).cpu()
    clamped = 2. * torch.nn.functional.silu(torch.tensor(2.)).item()
    expected = torch.tensor([[nan, nan, clamped, -clamped]], dtype=torch.bfloat16).repeat(1, n // 4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.all(actual.view(torch.int16)[actual.isnan()] == 0x7fff)


def _random_experts(torch, w, family, experts, n, k, signed, tables=None):
    """Prepare gate, up and down windows of experts with distinct random tables. Return them and a row maker.

    Supply a list as tables to share each composed table with the caller. The list receives the tables.
    """
    rng = torch.Generator().manual_seed(3002)
    pair, e4m3 = family == "TESSERA_E2M1_K2", family == "TESSERA_E4M3_K1"

    def rand(high, *shape):
        return torch.randint(high, shape, generator=rng)

    def nibbles(*shape):
        return (rand(256, *shape) & (0xff if signed else 0x77)).byte().cuda()

    rep = SimpleNamespace(word_layout="legacy", words=(rand(2**32, 32 * k) - 2**31).int().cuda(),
                          perm=torch.arange(k, dtype=torch.int32, device="cuda"),
                          runs=torch.tensor([[2, 0, k, 0]], dtype=torch.int32, device="cuda"))
    common = dict(rep=rep, rows=n, cols=k, window_bits=10, row_offset=0, initial_state=None)
    channel = (1 + torch.arange(n) % 3).float().cuda()
    plane, lut = rand(256, k // 16, n // 2).byte().cuda(), torch.arange(48, 64).byte().cuda()
    palette = torch.arange(0x20, 0x40)
    palette = (torch.cat((palette, palette | 0x80)) if signed else palette).byte().cuda()

    def window(role, expert):
        scale = 1. + .5 * ((expert + role) % 3)  # The split-K reducer reads only the scale of an expert.
        if pair:
            unit = SimpleNamespace(**common, arity=2, half=16, codes=nibbles(1024), scale_plane=plane, scale_lut=lut,
                                   global_scale=scale)
        elif e4m3:
            unit = SimpleNamespace(**common, family="e4m3", scale=channel * scale, native=palette,
                                   codes_of_state=rand(palette.numel(), 1024).byte().cuda())
        else:
            unit = SimpleNamespace(**common, family="value", scale=channel * scale,
                                   table=((rand(17, 1024) - 8 * signed) / 4).bfloat16().cuda())
        if tables is None:
            return w.prepare_window(unit)
        tables.append(unit.codes if pair else unit.native[unit.codes_of_state.long()] if e4m3 else unit.table)
        return w.prepare_window(unit, table=tables[-1])

    def rows(m):
        """Return activation rows as bytes or BF16, and their scales."""
        if pair:
            return nibbles(m, k // 2), (48 + 8 * rand(3, m, k // 16)).byte().cuda()
        if e4m3:
            return palette[rand(palette.numel(), m, k).cuda()], ((1 + rand(3, m)) * .5).float().cuda()
        return ((rand(9, m, k) - 4 * signed) / 2).bfloat16().cuda(), None

    return [[window(role, expert) for expert in range(experts)] for role in range(3)], rows


@pytest.mark.parametrize("k", [16, 64], ids=["one-part", "split-k"])
@pytest.mark.parametrize("family", ["TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"])
def test_device_routes_equal_dense_rows_and_replay_on_rdna(family, k):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w

    experts, top, n = 256, 8, 68
    input_global = 4. if family == "TESSERA_E2M1_K2" else 1.
    # gfx1151 WMMA is exact only without signed cancellation or a -0 product, so its fixture has no sign.
    (gates, ups, downs), rows = _random_experts(torch, w, family, experts, n, k, signed=arch == "gfx1201")
    pairs = w.prepare_experts(gates, ups, input_global=input_global)
    singles = w.prepare_experts(downs, input_global=input_global)
    # The fixture packs each column at rate 2. One unit of a stack carries the descriptors of the stack.
    price = partial(w.resident_bytes, family, n, (2,) * k, 10, routed=True)
    assert all(w.prepared_bytes(window) == price() for window in (*gates, *ups, *downs))
    for stack, units in ((pairs, 2 * experts), (singles, experts)):
        assert w.prepared_bytes(stack) == (units - 1) * price() + price(descriptors=experts)

    def typed(x):
        return x.view(torch.float8_e4m3fn) if family == "TESSERA_E4M3_K1" else x

    def bits(y):
        return y.view(torch.int16)

    def dense_rows(windows, x, scale, ids):
        """Project each flat slot through its expert alone. A dense launch reads no route plan."""
        out = torch.empty((ids.numel(), n), dtype=torch.bfloat16, device="cuda")
        for expert in ids.unique().tolist():
            slots = (ids.flatten() == expert).nonzero().flatten()
            out[slots] = w.dense(typed(x[slots]), windows[expert], a_scale=None if scale is None else scale[slots],
                                 input_global=input_global)
        return out

    for m in (1, 16, 128):
        x, scale = rows(m)
        flat_x, flat_scale = x.repeat_interleave(top, 0), None if scale is None else scale.repeat_interleave(top, 0)
        rng = torch.Generator().manual_seed(m)
        spread = torch.stack([torch.randperm(experts, generator=rng)[:top] for _ in range(m)])
        # Top-k IDs (248 empty experts at M=1), one set of 8 experts for all tokens, and each expert in turn.
        id_sets = (spread, spread[:1].expand(m, top).contiguous(), (torch.arange(m * top) % experts).view(m, top))
        ids = spread.cuda()

        def run(plan):
            flat = w.routed_gate_up(typed(x), pairs, plan, fused=False, a_scale=scale)
            fused = w.routed_gate_up(typed(x), pairs, plan, limit=2., a_scale=scale)
            down = w.routed_down(typed(flat_x), singles, plan, sorted_input=False, a_scale=flat_scale)
            return flat, fused, down, w.token_sum(down, top)

        run(w.route_plan(ids, experts))  # Load each extension before the capture.
        with torch.inference_mode(), torch.cuda.device(ids.device):
            graph = torch.cuda.CUDAGraph()
            # A capture refuses a device-to-host read, so the plan and the launches stay on the device.
            with torch.cuda.graph(graph):
                captured = run(w.route_plan(ids, experts))
            for other in id_sets:
                ids.copy_(other)
                graph.replay()
                plan, host = w.route_plan(ids, experts), w.route_plan(other, experts)
                assert torch.equal(plan.offsets.cpu(), host.offsets)
                assert torch.equal(plan.flat_sorted.cpu(), host.flat_sorted)
                assert plan.prefixes.keys() == host.prefixes.keys()
                assert all(torch.equal(plan.prefixes[block].cpu(), host.prefixes[block]) for block in host.prefixes)
                # The capture sizes its M blocks from the route count. The eager plan reads the largest expert.
                eager = run(plan)
                for replayed, direct in zip(captured, eager, strict=True):
                    assert torch.equal(bits(replayed), bits(direct))
                gate_up = [dense_rows(windows, flat_x, flat_scale, ids) for windows in (gates, ups)]
                assert torch.equal(bits(eager[0]), bits(torch.cat(gate_up, 1)))
                assert torch.equal(bits(eager[2]), bits(dense_rows(downs, flat_x, flat_scale, ids)))


@pytest.mark.parametrize("family", ["TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"])
def test_stack_keeps_the_tables_that_a_caller_replaces_on_rdna(family):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w

    experts, top, n, k, m = 8, 2, 68, 64, 16
    input_global = 4. if family == "TESSERA_E2M1_K2" else 1.
    tables = []
    (gates, ups, downs), rows = _random_experts(torch, w, family, experts, n, k, arch == "gfx1201", tables)
    assert all(window.table.data_ptr() == table.data_ptr() for window, table in zip((*gates, *ups, *downs), tables))
    pairs = w.prepare_experts(gates, ups, input_global=input_global)
    singles = w.prepare_experts(downs, input_global=input_global)
    x, scale = rows(m)
    flat_x, flat_scale = x.repeat_interleave(top, 0), None if scale is None else scale.repeat_interleave(top, 0)
    if family == "TESSERA_E4M3_K1":
        x, flat_x = x.view(torch.float8_e4m3fn), flat_x.view(torch.float8_e4m3fn)
    ids = (torch.arange(m * top) % experts).view(m, top).cuda()

    def run():
        plan = w.route_plan(ids, experts)
        return (w.routed_gate_up(x, pairs, plan, fused=False, a_scale=scale),
                w.routed_down(flat_x, singles, plan, sorted_input=False, a_scale=flat_scale))

    want = [y.clone() for y in run()]
    with torch.inference_mode(), torch.cuda.device(ids.device):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
    # The descriptors hold raw addresses. The caller now replaces each table that it shares with a window.
    held = [(table.data_ptr(), table.data_ptr() + table.nbytes) for table in tables]
    for table in tables:
        table.set_(table.clone())
    # Other bytes go to each block that the allocator has free.
    junk = [torch.zeros_like(tables[0]) for _ in range(4096)]
    graph.replay()
    for eager, replayed, expected in zip(run(), captured, want, strict=True):
        assert torch.equal(eager.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(replayed.view(torch.int16), expected.view(torch.int16))
    assert not any(first < block.data_ptr() + block.nbytes and block.data_ptr() < end
                   for block in junk for first, end in held)
    # A resize moves the bytes of a storage, so the stack refuses it, also for its descriptor table.
    for plane in pairs._native.tensors()[:2]:
        storage = plane.untyped_storage()
        with pytest.raises(RuntimeError, match="not resizable"):
            storage.resize_(2 * storage.nbytes())
    # The stack returns aliases, so a caller cannot replace a plane that the stack keeps.
    for plane in (*pairs._native.tensors()[1:], *singles._native.tensors()[1:]):
        plane.set_(torch.zeros_like(plane))
    for eager, expected in zip(run(), want, strict=True):
        assert torch.equal(eager.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("family", ["TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"])
def test_dense_window_keeps_the_table_that_a_caller_replaces_on_rdna(family):
    """#3021: no stack holds this window, so the window must keep the table that it shares."""
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w

    tables = []
    ((window, *_), *_), rows = _random_experts(torch, w, family, 1, 68, 64, arch == "gfx1201", tables)
    table = tables[0]
    assert window.table.data_ptr() == table.data_ptr()
    x, scale = rows(16)
    if family == "TESSERA_E4M3_K1":
        x = x.view(torch.float8_e4m3fn)

    def run():
        return w.dense(x, window, a_scale=scale, input_global=4. if family == "TESSERA_E2M1_K2" else 1.)

    want = run().clone()
    with torch.inference_mode(), torch.cuda.device(x.device):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
    # The captured launch holds the raw address of the table. The caller now replaces that table.
    held = table.data_ptr(), table.data_ptr() + table.nbytes
    table.set_(table.clone())
    # Other bytes go to each block that the allocator has free.
    junk = [torch.zeros_like(table) for _ in range(4096)]
    graph.replay()
    for got in (run(), captured):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert not any(held[0] < block.data_ptr() + block.nbytes and block.data_ptr() < held[1] for block in junk)
    # A resize moves the bytes of a storage, and the window returns aliases of the planes that it keeps.
    for plane in window._native.tensors():
        with pytest.raises(RuntimeError, match="not resizable"):
            plane.untyped_storage().resize_(2 * plane.nbytes)
        plane.set_(torch.zeros_like(plane))
    assert torch.equal(run().view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("field", [
    "words", "perm", "runs", "table", "scale", "initial_state", "tile_seeds", "shared_table",
])
def test_prepare_window_refuses_negative_views(compact_unit, field):
    import torch
    from tessera.errors import GrammarError
    from tessera.rdna_window import prepare_window

    unit = compact_unit
    rep = unit.rep
    kwargs = {}
    if field in ("words", "perm", "runs"):
        setattr(rep, field, getattr(rep, field)._neg_view())
    elif field == "tile_seeds":
        seeds = torch.zeros((3, unit.cols), dtype=torch.int32)
        seeds[0] = unit.initial_state
        kwargs["tile_seeds"] = seeds._neg_view()
    elif field == "shared_table":
        kwargs["table"] = unit.table.clone()._neg_view()
    else:
        setattr(unit, field, getattr(unit, field)._neg_view())
    with pytest.raises(GrammarError, match="negative view"):
        prepare_window(unit, **kwargs)


@pytest.mark.parametrize("field", ["native", "codes_of_state"])
def test_prepare_window_e4m3_refuses_negative_table_inputs(monkeypatch, field):
    torch = pytest.importorskip("torch")
    from tessera import rdna_window as w
    from tessera.errors import GrammarError

    monkeypatch.setattr(w, "_extension", lambda *_: pytest.fail("entered JIT before negative-view check"))
    rep = SimpleNamespace(word_layout="legacy", words=torch.zeros(16, dtype=torch.int32))
    unit = SimpleNamespace(
        rep=rep, family="e4m3", rows=4, cols=16, window_bits=10, row_offset=0, initial_state=None,
        scale=torch.ones(4), native=torch.zeros(4, dtype=torch.uint8),
        codes_of_state=torch.zeros(1024, dtype=torch.uint8),
    )
    setattr(unit, field, getattr(unit, field)._neg_view())
    with pytest.raises(GrammarError, match="negative view"):
        w.prepare_window(unit)


@pytest.mark.parametrize("case", [
    "bf16_x", "e4m3_x", "e4m3_scale", "route_weight", "token_sum", "token_sum_shared",
    "e2m1_uint8_passthrough", "noncontig_passthrough",
])
def test_lazy_negative_inputs_reach_native(monkeypatch, case):
    torch = pytest.importorskip("torch")
    from tessera import rdna_window as w

    calls = []
    monkeypatch.setattr(w, "_extension", lambda *_: SimpleNamespace(
        project=lambda *args: calls.append(args),
        token_sum=lambda *args: calls.append(args),
    ))
    if case == "bf16_x":
        src = torch.tensor([[1., -0.] * 8], dtype=torch.bfloat16)
        w.dense(src._neg_view(), w.Window(0, None))
        actual = calls[0][0]
        assert not actual.is_neg() and torch.equal(actual.view(torch.uint8), (-src).view(torch.uint8))
    elif case == "e4m3_x":
        src = torch.tensor([[1., -0.] * 8]).to(torch.float8_e4m3fn)
        w.dense(src._neg_view(), w.Window(1, None), a_scale=torch.ones(1))
        actual = calls[0][0]
        assert not actual.is_neg() and torch.equal(actual.view(torch.uint8), src.view(torch.uint8) ^ 0x80)
    elif case == "e4m3_scale":
        x = torch.ones(1, 16).to(torch.float8_e4m3fn)
        src = torch.tensor([1.5])
        w.dense(x, w.Window(1, None), a_scale=src._neg_view())
        actual = calls[0][3]
        assert not actual.is_neg() and torch.equal(actual.view(torch.uint8), (-src).view(torch.uint8))
    elif case == "route_weight":
        x = torch.ones(1, 16, dtype=torch.bfloat16)
        routes = w.route_plan(torch.zeros(1, 1, dtype=torch.int32), 1)
        src = torch.tensor([0.5])
        w.routed_down(x, w.Experts(0, None), routes, route_weight=src._neg_view())
        actual = calls[0][6]
        assert not actual.is_neg() and torch.equal(actual.view(torch.uint8), (-src).view(torch.uint8))
    elif case == "token_sum":
        src = torch.tensor([[1., -0.]], dtype=torch.bfloat16)
        w.token_sum(src._neg_view(), 1)
        actual = calls[0][0]
        assert not actual.is_neg() and torch.equal(actual.view(torch.uint8), (-src).view(torch.uint8))
    elif case == "token_sum_shared":
        routed = torch.tensor([[1., -2.]], dtype=torch.bfloat16)
        shared = torch.tensor([[3., -0.]], dtype=torch.bfloat16)
        w.token_sum_shared(routed._neg_view(), 1, shared._neg_view())
        assert not calls[0][0].is_neg() and torch.equal(calls[0][0].view(torch.uint8), (-routed).view(torch.uint8))
        assert not calls[0][2].is_neg() and torch.equal(calls[0][2].view(torch.uint8), (-shared).view(torch.uint8))
    elif case == "e2m1_uint8_passthrough":
        # Boundary guard: non-floating-point packed bytes must stay flagged so C++ refuses them instead of two's-complement mangling.
        x = torch.full((1, 8), 0x22, dtype=torch.uint8)
        s = torch.full((1, 1), 0x38, dtype=torch.uint8)
        w.dense(x._neg_view(), w.Window(2, None), a_scale=s._neg_view())
        assert calls[0][0].is_neg() and calls[0][3].is_neg()
    else:
        # Boundary guard: non-contiguous negative views must stay uncloned so C++ refuses them.
        src = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16).t()
        assert not src.is_contiguous()
        w.dense(src._neg_view(), w.Window(0, None))
        assert calls[0][0].is_neg() and not calls[0][0].is_contiguous()


@pytest.mark.parametrize("family", ["TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"])
def test_lazy_negative_views_on_rdna(family):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w

    n, k, bits = 8, 16, 10
    pair = family == "TESSERA_E2M1_K2"
    fam_id = 2 if pair else (0 if family == "TESSERA_BF16_K1" else 1)
    words = torch.zeros(k * 16, dtype=torch.int32, device="cuda")
    rep = SimpleNamespace(word_layout="legacy", words=words, perm=torch.arange(k, dtype=torch.int32, device="cuda"),
                          runs=words.new_tensor([[1, 0, k, 0]]))
    common = dict(rep=rep, rows=n, cols=k, window_bits=bits, row_offset=0, initial_state=None)
    if pair:
        unit = SimpleNamespace(**common, arity=2, half=16, codes=words.new_full((1024,), 0x22).byte(),
                               scale_plane=words.new_zeros((1, n // 2)).byte(),
                               scale_lut=words.new_full((16,), 0x38).byte(), global_scale=1.)
        x = words.new_full((2, k // 2), 0x22).byte()
        a_scale = words.new_full((2, 1), 0x38).byte()
    else:
        unit = SimpleNamespace(**common, family="value" if fam_id == 0 else "e4m3",
                               scale=words.new_ones((n,)).float(), table=words.new_ones((1024,)).bfloat16(),
                               native=words.new_full((1,), 0x38).byte(),
                               codes_of_state=words.new_zeros((1024,)).byte())
        x = torch.ones((2, k), device="cuda", dtype=torch.bfloat16 if fam_id == 0 else torch.float8_e4m3fn)
        a_scale = None if fam_id == 0 else torch.ones((2,), device="cuda", dtype=torch.float32)

    prepared = w.prepare_window(unit)
    stack = w.prepare_experts([prepared])
    ext = w._extension(x, fam_id)
    routes = w.route_plan(torch.zeros((2, 1), dtype=torch.int32, device="cuda"), 1)
    rw = torch.full((2,), 0.5, dtype=torch.float32, device="cuda")

    if not pair:
        y = w.dense(x, prepared, a_scale=a_scale)
        assert torch.equal(w.dense(x._neg_view(), prepared, a_scale=a_scale), -y)
        if a_scale is not None:
            assert torch.equal(w.dense(x, prepared, a_scale=a_scale._neg_view()), -y)
        down = w.routed_down(x, stack, routes, a_scale=a_scale, route_weight=rw)
        assert torch.equal(w.routed_down(x, stack, routes, a_scale=a_scale, route_weight=rw._neg_view()), -down)
        if fam_id == 0:
            shared = torch.full((1, n), 3., device="cuda", dtype=torch.bfloat16)
            assert torch.equal(w.token_sum(down._neg_view(), 2), -w.token_sum(down, 2))
            assert torch.equal(w.token_sum_shared(down._neg_view(), 2, shared._neg_view()),
                               -w.token_sum_shared(down, 2, shared))
    else:
        # Packed uint8 E2M1 inputs must be refused rather than two's-complement mangled.
        with pytest.raises(ValueError, match="negative view"):
            w.dense(x._neg_view(), prepared, a_scale=a_scale)
        with pytest.raises(ValueError, match="negative view"):
            w.dense(x, prepared, a_scale=a_scale._neg_view())

    # Direct native C++ entry points must refuse lazy-negative views on every operand, including M=0.
    for rows_n in (2, 0):
        xr = x[:rows_n]
        sr = None if a_scale is None else a_scale[:rows_n]
        rr = w.route_plan(torch.zeros((rows_n, 1), dtype=torch.int32, device="cuda"), 1)
        rwr = rw[:rows_n]
        with pytest.raises(ValueError, match="negative view"):
            ext.project(xr._neg_view(), prepared._native, None, sr, [], 0, None, 1, 0, 0, 0., 1., False)
        if sr is not None:
            with pytest.raises(ValueError, match="negative view"):
                ext.project(xr, prepared._native, None, sr._neg_view(), [], 0, None, 1, 0, 0, 0., 1., False)
        tables = [rr.offsets, rr.flat_sorted, rr.prefixes[16]]
        for table in range(len(tables)):
            negative = [t._neg_view() if i == table else t for i, t in enumerate(tables)]
            with pytest.raises(ValueError, match="negative view"):
                ext.project(xr, None, stack._native, sr, negative, 16, rwr, 1, 0, 1, 0., 1., False)
        with pytest.raises(ValueError, match="negative view"):
            ext.project(xr, None, stack._native, sr, tables, 16, rwr._neg_view(), 1, 0, 1, 0., 1., False)
        if fam_id == 0:
            routed_bf16 = torch.ones((rows_n, n), device="cuda", dtype=torch.bfloat16)
            shared_bf16 = torch.ones((rows_n, n), device="cuda", dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="negative view"):
                ext.token_sum(routed_bf16._neg_view(), 1, None)
            with pytest.raises(ValueError, match="negative view"):
                ext.token_sum(routed_bf16, 1, shared_bf16._neg_view())

    # Direct native prepare refusal on GPU (words, scale, table, shared_table, lut).
    unit_table = unit.codes if pair else (unit.table if fam_id == 0 else unit.native[unit.codes_of_state.long()])
    unit_scale = unit.scale_plane if pair else unit.scale
    unit_lut = unit.scale_lut if pair else None
    for idx in (0, 3, 4, 12, *( (5,) if pair else () )):
        args = [rep.words, rep.perm, rep.runs, unit_table, unit_scale, unit_lut, None, None,
                n, k, bits, 1., unit_table.clone()]
        args[idx] = args[idx]._neg_view()
        with pytest.raises(ValueError, match="negative view"):
            ext.prepare(*args)


def test_piece_major_refused_before_extension(monkeypatch):
    torch = pytest.importorskip("torch")
    from tessera import rdna_window
    from tessera.errors import GrammarError
    from window_pack_reference import pack_bitstream

    rep = pack_bitstream(torch.arange(512 * 16).view(512, 16) % 16, [4] * 16)
    unit = SimpleNamespace(rep=rep.with_word_layout("piece_major"), family="value", scale=torch.ones(512),
                           table=torch.arange(1024).bfloat16(), initial_state=None, row_offset=0)
    monkeypatch.setattr(rdna_window, "_extension", lambda *_: pytest.fail("looked up extension"))
    with pytest.raises(GrammarError, match="rdna_window.*piece_major"):
        rdna_window.prepare_window(unit)


@pytest.mark.parametrize("wave,extra,reason", [
    (32, "", None), (64, "", "wave=64"), (32, "v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]", "WMMA"),
])
def test_token_sum_isa_audit_requires_wave32_and_no_wmma(wave, extra, reason):
    from _rdna_sum_routes_isa import sum_routes_failures

    access = {1: "b16", 4: "b64", 8: "b128"}
    names = {v: f"_ZN7tessera4rdna17sum_routes_kernelILi{v}EEEvPKtS3_Ptiiij" for v in access}
    text = "".join(f"{n}:\n\tglobal_load_{access[v]} v0, v[0:1], off\n\tglobal_store_{access[v]} v[0:1], v0, off\n"
                   f"\t{extra}\n.amdhsa_kernel {n}\n\t.amdhsa_private_segment_fixed_size 0\n"
                   "\t.amdhsa_group_segment_fixed_size 0\n.end_amdhsa_kernel\n" for v, n in names.items())
    text += ".amdgpu_metadata\n" + "".join(
        f"  - .args: []\n    .name: {n}\n    .sgpr_count: 20\n    .sgpr_spill_count: 0\n    .vgpr_count: 9\n"
        f"    .vgpr_spill_count: 0\n    .wavefront_size: {wave}\n" for n in names.values())
    # The positive control has no failure. Each fault is refused once for each of the three kernels.
    assert [reason in failure for failure in sum_routes_failures(text, "gfx1201")] == ([True] * 3 if reason else [])
