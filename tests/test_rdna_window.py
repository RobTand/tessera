"""Check the RDNA reader on CPU and the public window operations on HIP."""
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_host_reader_and_lds(tmp_path):
    driver = ROOT / "tests/csrc/test_rdna_window.hip"
    reader = ROOT / "src/tessera/serving/csrc/rdna_window_reader.cuh"
    binary = tmp_path / "reader"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-x", "c++",
                    "-I", str(reader.parent), str(driver), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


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


@pytest.mark.parametrize("family", ["TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"])
def test_public_operations_on_rdna(family):
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm wave32 device")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx1151", "gfx1201"):
        pytest.skip("requires gfx1151 or gfx1201")
    from tessera import rdna_window as w
    from window_pack_reference import pack_bitstream

    n, k, bits = 20, 32, 10
    pair = family == "TESSERA_E2M1_K2"
    r = torch.arange(n // (2 if pair else 1))[:, None]
    col = torch.arange(k)
    rates = tuple(3 if i % 2 else 4 for i in range(k))
    codes = (3 * r + col + 1) % 8
    rep = pack_bitstream(codes, rates)
    initial = (col * 13 + 5).int()
    state = initial.long()
    states = []
    for row in codes:
        state = ((state << torch.tensor(rates)) | row) % (1 << bits)
        states.append(state)
    idx = torch.stack(states)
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
        weight = values[idx] * channel[:, None]
    for obj in (unit, rep):
        for name, tensor in vars(obj).items():
            if torch.is_tensor(tensor):
                setattr(obj, name, tensor.cuda())
    window = w.prepare_window(unit)
    for m in (0, 1, 5, 8, 9, 17, 33):
        rows = torch.arange(m)[:, None]
        a = (rows + col) % 4
        if pair:
            q = (a[:, ::2] | a[:, 1::2] << 4).byte()
            scales = torch.full((m, k // 16), 0x38, dtype=torch.uint8)
            real = mag[a]
        elif family == "TESSERA_E4M3_K1":
            q = a.to(torch.float8_e4m3fn)
            scales = ((rows % 3 + 1) * .5).float()
            real = a * scales
        else:
            q, scales, real = a.bfloat16(), None, a.float()
        args = dict(a_scale=scales.cuda() if scales is not None else None, input_global=2. if pair else 1.)
        q = q.cuda()
        expected = (real.float() @ weight.T).bfloat16()
        with torch.cuda.stream(torch.cuda.Stream()):
            torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
            assert torch.equal(w.dense(q, window, **args).cpu(), expected)
            ids = ((rows % 2) * 2).expand(m, 2).contiguous()
            routes = w.route_plan(ids.cuda(), 3)
            experts = [window] * 3
            flat = w.routed_gate_up(q, experts, experts, routes, fused=False, **args)
            want = expected.repeat_interleave(2, 0)
            assert torch.equal(flat.cpu(), torch.cat((want, want), 1))
            order = torch.argsort(ids.flatten(), stable=True)
            gate = want[order].float().clamp(max=2.)
            act = (gate / (1 + (-gate).exp()) * want[order].float().clamp(-2., 2.)).bfloat16()
            assert torch.equal(w.routed_gate_up(q, experts, experts, routes, limit=2., **args).cpu(), act)
            rw = torch.tensor([.5, -.25]).expand(m, 2).contiguous()
            down_args = dict(args)
            if scales is not None:
                down_args["a_scale"] = scales.repeat_interleave(2, 0)[order].cuda()
            down_x = q.view(torch.uint8) if q.dtype == torch.float8_e4m3fn else q
            down_x = down_x.repeat_interleave(2, 0)[order.cuda()].view(q.dtype)
            down = w.routed_down(down_x, experts, routes, route_weight=rw.cuda(), **down_args)
            routed = (want.float() * rw.reshape(-1, 1)).bfloat16()
            assert torch.equal(down.cpu(), routed)
            total = routed.reshape(m, 2, n).float().sum(1).bfloat16()
            assert torch.equal(w.token_sum(down, 2).cpu(), total)
            assert torch.equal(w.token_sum_shared(down, 2, expected.cuda()).cpu(), (total + expected).bfloat16())
