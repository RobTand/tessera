"""Check native E2M1 weight scales at the serving and launch boundaries on CPU."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tessera import routed_fused as rf
from tessera import routed_fused_e2m1 as fe
from tessera.errors import GrammarError


@pytest.fixture(params=[16, 32, 64, 128, 256])
def grouped_unit(request):
    from tessera.compact_prep import WindowLutUnit
    from tessera.lane_planes import pack_scale_nibbles
    from window_pack_reference import pack_bitstream

    half = request.param
    n = 512
    idx = (torch.arange(n)[:, None] + torch.arange(n // half)) % 16
    rep = pack_bitstream(torch.zeros(n // 2, n), (4,) * n)
    return WindowLutUnit(rep, torch.full((16384,), 0x22, dtype=torch.uint8),
                         pack_scale_nibbles(idx, n, n, half), torch.arange(48, 64, dtype=torch.uint8),
                         1., 14, n, n, 2, half, torch.zeros(n, dtype=torch.int32), 0)


def test_native_scale_price_and_admission(grouped_unit):
    from tessera.serving.storage import resident_storage_bytes
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    from window_pack_reference import cut_tail

    u = replace(grouped_unit, rep=cut_tail(grouped_unit.rep, fe.TAIL_TUPLES))
    assert fe.dense_role_reason(u) is None
    role = fe._dense_role(u, torch.tensor(1.))
    assert role.half == u.half and role.plane.data_ptr() == u.scale_plane.data_ptr()
    layout = dict(rows=u.rows, cols=u.cols, rates=u.rep.rates, half=u.half, arity=2, window_bits=14, tile_rows=512)
    price = dense_resident_bytes_resident_mode("TESSERA_NVFP4", u.rows, u.cols, native_roles=[layout])
    assert price == resident_storage_bytes(role.named_tensors())
    for bad in (u.scale_plane[:-1], torch.cat((u.scale_plane, u.scale_plane[:16])), u.scale_plane.int()):
        assert "scale_plane" in fe.dense_role_reason(replace(u, scale_plane=bad))
        with pytest.raises(GrammarError, match="plane"):
            replace(role, plane=bad[None])
    assert "half" in fe.dense_role_reason(replace(u, cols=384, half=256))
    for half in (8, 48, 512, 16.0):
        assert "half" in fe.dense_role_reason(replace(u, half=half))
        with pytest.raises(ValueError, match="half"):
            dense_resident_bytes_resident_mode("TESSERA_NVFP4", u.rows, u.cols, native_roles=[dict(layout, half=half)])


def test_native_scale_gather(grouped_unit, monkeypatch):
    from tessera.serving import tied_vocab as tv

    r = fe._dense_role(grouped_unit, None)
    ids = torch.tensor([0, 1, 253, 511, -1, 512])
    args = [ids, r.words, r.codes, r.init, r.has_init, r.plane, r.lut, r.weight_global,
            r.runs, r.desc, r.rows, r.tile_words]
    half = grouped_unit.half
    want = (ids[:, None] + torch.arange(r.cols) // half) % 16
    want = r.lut.flatten().view(torch.float8_e4m3fn).float()[want].bfloat16()
    want[-2:] = 0
    assert torch.equal(tv._fused_gather_e2m1(*args), want)
    assert tv._fused_gather_e2m1_fake(*args).shape == want.shape
    seen = []

    def native(flat, out, *planes):
        seen.append(planes[-1])
        out.zero_()

    def dispatch(ids, rows, cols, launch, reference):
        out = torch.empty_like(want)
        launch(ids, out)
        return out

    monkeypatch.setattr(tv, "_gather_ext", lambda *_: SimpleNamespace(dense_gather_fp4=native))
    monkeypatch.setattr(tv, "gather_rows", dispatch)
    tv._fused_gather_e2m1(*args)
    assert seen == [half.bit_length() - 5]
    args[0] = ids[:0]
    for bad in (r.plane[:, :-1], r.plane.new_empty((1, r.plane.numel() + 1)), r.plane[:, :0]):
        args[5] = bad
        for gather in (tv._fused_gather_e2m1, tv._fused_gather_e2m1_fake):
            with pytest.raises(ValueError, match="plane"):
                gather(*args)


def test_native_scale_routed(grouped_unit, monkeypatch):
    from tessera.native_window_moe import WindowUnitAxis
    from tessera.serving.nvfp4_moe_route import _window_bundles

    u = grouped_unit
    other = 16 if u.half != 16 else 256
    gu = WindowUnitAxis(1, ("gate_proj", "up_proj"), family="e2m1")
    dn = WindowUnitAxis(1, ("down_proj",), family="e2m1")
    gu.put("gate_proj", 0, u)
    gu.put("up_proj", 0, u)
    dn.put("down_proj", 0, replace(u, half=other, scale_plane=u.scale_plane.new_zeros(u.rows * u.cols // (2 * other))))
    classes = [{"start": 0, "end": 1, "q256": {"w13": [512, 512], "w2": [512]}}]
    stack = _window_bundles({"w13": gu, "w2": dn}, 1, classes)
    gate, up, down = stack.gate, stack.up, stack.down
    lib = Mock()
    monkeypatch.setattr(fe, "_ext", lambda: lib)
    monkeypatch.setattr(fe, "_sm_count", lambda _: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(fe, "smem_reason", lambda *_: None)
    with monkeypatch.context() as patch:
        patch.setattr(type(gate), "device", torch.device("cuda"))
        check = fe.fused_routed_e2m1_supported
        assert check(gate, up, down) is None
        assert "half" in check(gate, down, down)
        assert "half" in check(gate, up, replace(down, half=8))
        assert "half" in check(gate, up, replace(down, half=256, cols=384))
        for delta in (-16, 16):
            plane = down.scale_plane_all.new_empty((1, down.scale_plane_all.size(1) + delta))
            assert "scale_plane_all" in check(gate, up, replace(down, scale_plane_all=plane))
        patch.setattr(fe, "_static_global", lambda value, *args: torch.tensor(value))
        owners = [fe.FusedRoutedE2M1MoE.from_bundles(gate, up, down, **opts)
                  for opts in (dict(two_term_act=True), dict(gs13=1., gs2=1.))]
    ids = torch.zeros(1, 1, dtype=torch.int32)
    routing = rf._routing_tables(ids, torch.ones(1, 1), 1, torch.device("cpu"), (fe.BM, fe.BM_T2))
    out = torch.empty(0)
    for moe, launch in zip(owners, (lib.routed_fused_forward_fp4_t2, lib.routed_fused_forward_fp4)):
        for mode in (0, 1, 2):
            moe._launch(mode, out, out, routing, a_row_mode=0, mul_weight=False, limit=float("inf"), out=out)
        assert [c.args[-1] for c in launch.call_args_list] == [h.bit_length() - 5 for h in (u.half, u.half, other)]


def test_native_scale_dense_launch(grouped_unit, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from tessera.serving import nvfp4_quant, nvfp4_route as route

    u = grouped_unit
    r = fe._dense_role(u, torch.tensor(1.))
    lib = Mock()
    monkeypatch.setattr(fe, "_ext", lambda: lib)
    monkeypatch.setattr(fe, "_sm_count", lambda _: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with FakeTensorMode(allow_non_fake_inputs=True):
        def fake(t):
            return torch.empty_like(t, device="cuda:0") if isinstance(t, torch.Tensor) else t

        x = torch.empty(1, u.cols, device="cuda:0", dtype=torch.bfloat16)
        q = x.new_empty((2, 1, u.cols // 2), dtype=torch.uint8)
        sf = x.new_empty((2, 1, u.cols // 16), dtype=torch.uint8)
        g = x.new_empty((2, 1), dtype=torch.float32)
        monkeypatch.setattr(route, "a4_quantize_activation", lambda *_: (q.select(0, 0), sf.select(0, 0)))
        monkeypatch.setattr(nvfp4_quant, "quantize_nvfp4_multi_term_cuda", lambda *_: (q, sf, g))
        args = [[fake(getattr(r, name))] for name in ("rows", "tile_words", "slot_words", "words", "codes", "init",
                                                      "has_init", "plane", "lut", "ratio", "runs", "desc")]
        for gs, launch in ((fake(r.gs), lib.dense_forward_fp4), (None, lib.dense_forward_fp4_t2)):
            route._project(x, gs, *args)
            assert launch.call_args.args[-1] == u.half.bit_length() - 5
        args[7] = [q.new_empty((1, 17))]
        with pytest.raises(ValueError, match="plane"):
            route._project(x.new_empty((0, u.cols)), None, *args)
