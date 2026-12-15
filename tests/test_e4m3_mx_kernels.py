"""Check the E4M3 MX launch contract and original-column scale lookup."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from tessera import rdna_regdirect as rd
from tessera.errors import GrammarError


def test_rdna_mx_requires_whole_blocks():
    assert rd.mx_scale_group_k(512, 4) == 128
    assert rd.mx_scale_group_k(512, 2) == 256
    for blocks in (0, 1, 3, 8, 16):
        with pytest.raises(GrammarError, match="128.*256"):
            rd.mx_scale_group_k(512, blocks)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.mark.parametrize("token,hardware", [("sm_89", False), ("sm_90", False), ("sm_120", True), ("sm_121", True)])
def test_mx_build_and_width_contract(torch, token, hardware):
    from tessera import routed_fused as rf

    flags = rf._cflags(token, True, True)
    assert f"-DTESSERA_ROUTED_FUSED_MX_MMA={int(hardware)}" in flags
    assert f"code={token}{'a' if hardware else ''}" in flags[-1]
    assert dict(rf.library_abi(token)) == dict(MX_SCALE_SUPPORTED=True, MX_HARDWARE_MMA=hardware,
                                               MX_MIN_SCALE_SHIFT=0 if hardware else 2, MX_MAX_SCALE_SHIFT=3)
    for shift, width in enumerate((32, 64, 128, 256)):
        if hardware or width >= 128:
            assert rf.mx_scale_shift("e4m3mma", token, 512, width) == shift
        else:
            with pytest.raises(GrammarError, match=token + ".*128.*256"):
                rf.mx_scale_shift("e4m3mma", token, 512, width)
    for width in (0, 16, 96, 512, True):
        with pytest.raises(GrammarError, match="scale_group_k"):
            rf.mx_scale_shift("e4m3mma", token, 512, width)
    for library in ("value", "e4m3"):
        with pytest.raises(GrammarError, match="e4m3mma"):
            rf.mx_scale_shift(library, token, 512, 256)
    plane = torch.full((128, 4), 130, dtype=torch.uint8)
    role = rf.FusedDenseWindowRole("e4m3", 128, 512, None, torch.empty(1, dtype=torch.uint8),
                                   None, None, plane, None, None, 64 * 512, 8)
    assert role.mx_scale is role.scale is plane
    assert torch.equal(role.with_unit_scale().scale, torch.full_like(plane, 127))
    for two_term in (True, False):
        shapes = {rf._dense_geometry(role, m, 16, torch.empty(m, 128), (2,), two_term=two_term)
                  for m in (1, 32, 64, 129)}
        assert len(shapes) == 1


def test_class_views_use_exact_unpadded_mx_offsets(torch):
    from tessera import routed_fused as rf

    @dataclass
    class _Stack:
        mx_scale_all: torch.Tensor
        expert_scale_group_ks: tuple = (128, 256, 256)
        rows: int = 2
        cols: int = 512
        experts: int = 3
        device = torch.device("cpu")
        words_all: object = torch.arange(6)
        word_off: object = torch.tensor([0, 2, 4])
        total_words: object = torch.tensor([2, 2, 2])
        runs_all: object = torch.arange(12)
        run_off: object = torch.arange(4)
        table_all: object = None
        codes_all: object = None
        native_all: object = None
        scale_all: object = None
        init_all: object = None
        has_init: object = None
        tile_words: object = None
        perm_all: object = None
        scale_plane_all: object = None
        scale_lut_all: object = None
        global_all: object = None

    plane = torch.arange(16, dtype=torch.uint8)
    bundle = _Stack(plane)
    view = rf.grouped_class_view(bundle, 1, 3)
    assert view.mx_scale_all.data_ptr() == plane[8:].data_ptr()
    assert torch.equal(view.mx_scale_all, plane[8:].view(2, 2, 2))
    assert view.expert_scale_group_ks == (256, 256)
    uniform = rf.grouped_class_view(_Stack(plane[:12].view(3, 4), None), 1, 3)
    assert torch.equal(uniform.words_all, bundle.words_all[2:].view(2, 2))
    assert torch.equal(uniform.mx_scale_all, plane[4:12].view(2, 2, 2))
    with pytest.raises(GrammarError, match="scale_group_k"):
        rf.grouped_class_view(bundle, 0, 2)
    for bad in (plane[:-1], plane.int(), plane.repeat_interleave(2)[::2]):
        with pytest.raises(GrammarError, match="mx_scale_all"):
            rf.grouped_class_view(replace(bundle, mx_scale_all=bad), 1, 3)


def _vocab(torch):
    from tessera.rdna_fragment_wire import repack_codes

    rates = [r for r in (4, 3) * 16 for _ in range(16)]
    wire = repack_codes(torch.zeros(65, 512, dtype=torch.uint8), rates, projection_group="down", window_bits=10)
    return wire, torch.full((1, 1, 1024), 0x38, dtype=torch.uint8)


@pytest.mark.parametrize("width", [128, 256])
def test_rdna_gather_applies_mx_in_original_order(torch, width):
    from tessera.serving import rdna_window_dispatch as dispatch

    wire, tables = _vocab(torch)
    scales = torch.full((1, 1, 65, 512 // width), 127, dtype=torch.uint8)
    assert rd.resident_bytes(65, [r for r in (4, 3) * 16 for _ in range(16)], projection_group="down",
                             window_bits=10, mx_k=width) == rd.prepared_bytes(rd.E4M3Stack(wire, tables, scales))
    scales[0, 0, 64, :2] = torch.tensor([0, 254])
    scales[0, 0, 1, :2] = torch.tensor([126, 129])
    ids = torch.tensor([64, 1, -1, 65])
    want = torch.ones(4, 512)
    want[0, :width], want[0, width:2*width] = 2.**-127, 2.**127
    want[1, :width], want[1, width:2*width] = .5, 4.
    want[2:] = 0
    got = dispatch._rdna_gather_e4m3(ids, *wire.planes(), tables, scales, wire.rows, wire.window_bits)
    assert torch.equal(got.view(torch.int16), want.bfloat16().view(torch.int16))


def test_rdna_mx_refusals_before_empty_work(torch):
    from tessera.serving import rdna_window_dispatch as dispatch

    wire, tables = _vocab(torch)
    x = torch.empty(0, 512, dtype=torch.bfloat16)
    scales = torch.empty(1, 1, 65, 4, dtype=torch.uint8)
    for bad in (scales.view(1, 1, 260), scales[:, :, :64], scales[..., ::2], scales.int(),
                *(scales.new_empty(1, 1, 65, n) for n in (0, 1, 3, 8, 16))):
        with pytest.raises(GrammarError, match="w_scale"):
            rd.forward(wire, tables, bad, x.byte(), torch.empty(0))
        with pytest.raises((GrammarError, ValueError), match="scale"):
            rd.gather(torch.empty(0, dtype=torch.int64), wire, tables, bad)
        args = ([bad], [65], [10])
        for op, inputs in ((dispatch._rdna_dense_e4m3, (x, None)), (dispatch._rdna_dense_e4m3_t2, (x,))):
            with pytest.raises(GrammarError, match="scale"):
                op(*inputs, *([v] for v in wire.planes()), [tables], *args)
        for op in (dispatch._rdna_routed_e4m3, dispatch._rdna_routed_e4m3_t2):
            with pytest.raises(GrammarError, match="scale"):
                op(x, torch.empty(0, 1, dtype=torch.int32), torch.empty(0, 1), None,
                   [*wire.planes(), tables, bad], [*wire.planes(), tables, scales], 65, 512, 10, 10, False, float("inf"))


def test_legacy_rdna_window_refuses_mx(torch):
    from tessera import rdna_window

    unit = SimpleNamespace(rep=SimpleNamespace(word_layout="legacy"), family="e4m3", mx_scale=torch.zeros(1, 2))
    with pytest.raises(GrammarError, match="MX"):
        rdna_window.prepare_window(unit)


def test_native_mx_column_map_and_split(torch):
    if torch.version.hip or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires NVIDIA E4M3 MMA")
    from tessera import routed_fused as rf

    lib = rf._ext("e4m3mma")
    with torch.device("cuda"):
        k, n, m = 512, 132, 16
        ids = torch.arange(m)
        x = torch.zeros(m, k)
        x[ids, ids * 32] = 1
        x = x.to(torch.float8_e4m3fn)
        a = 1 + ids.float() % 3
        tile = 64 * k
        words = torch.zeros(1, tile, dtype=torch.int32)
        table = torch.full((1, 16384), 0x38, dtype=torch.uint8)
        init = torch.zeros(1, k, dtype=torch.int32)
        has = torch.zeros(1, dtype=torch.int32)
        runs = torch.tensor([[4, 0, k, 0, 0, k, 0, 0]], dtype=torch.int32)
        desc = torch.zeros(1, m, 12, dtype=torch.int32)
        counter = torch.zeros_like(has)
        out = torch.empty(m, n, dtype=torch.bfloat16)
        gather = torch.empty(m, k, dtype=torch.bfloat16)
        for shift in range(4):
            blocks = m >> shift
            exps = (torch.arange(n)[:, None] + torch.arange(blocks)) % 9 - 4
            plane = (127 + exps).byte()
            def read(p):
                lib.dense_gather_mx(ids, gather, words, table, init, has, p, runs, desc, n, tile, shift)
            if shift < lib.MX_MIN_SCALE_SHIFT:
                with pytest.raises(RuntimeError, match="128.*256"):
                    read(plane)
                continue
            for bad in (plane.float(), plane[:-1], plane.T):
                with pytest.raises(RuntimeError, match="mx_scale"):
                    read(bad)
            read(plane)
            weights = 2. ** exps.float()
            assert torch.equal(gather, weights[:m].repeat_interleave(32 << shift, 1).bfloat16())
            want = (weights[:, ids >> shift].T * a[:, None]).bfloat16()
            for s in (1, 3):
                counter.zero_()
                partial = torch.empty(s, m, n)
                lib.dense_forward_mx(True, x, a, words, table, init, has, plane, runs, desc, tile, 8,
                                     counter, s, partial, out, 1, 64, shift)
                assert torch.equal(out, want)
                lib.dense_forward_t2_mx(x.repeat(2, 1, 1), a.repeat(2, 1), [words], [table], [init], [has],
                                        [plane], [runs], [desc], tile, 8, counter, s, torch.empty(s, m, n, 2),
                                        out, 1, 64, None, True, shift)
                assert torch.equal(out, want * 2)
            for mode in (0, 1, 2):
                w = plane[:128].unsqueeze(0)
                u = w.flip(1)
                y = want[:, :128]
                if mode == 0:
                    # With gate >= 32, SwiGLU is exactly the product of the two BF16 values.
                    w = w + 9
                    expected = (y * 512) * y.flip(1)
                else:
                    expected = torch.cat((y, y.flip(1)), 1)[:, None] if mode == 1 else y * .5
                result = torch.empty_like(expected, memory_format=torch.contiguous_format)
                for terms in (1, 2):
                    op = lib.routed_fused_forward_mx if terms == 1 else lib.routed_fused_forward_t2_mx
                    counter.zero_()
                    op(mode, True, x if terms == 1 else x.repeat(2, 1, 1), a if terms == 1 else a.repeat(2, 1),
                       words, words, table, table, init, init, has, has, w, u, runs, runs, desc, desc,
                       tile, 8, False, torch.tensor([0, m], dtype=torch.int32), ids.int(), torch.full((m,), .5),
                       torch.tensor([0, 1], dtype=torch.int32), counter, 1, 0, mode == 2, float("inf"),
                       result, 1, 64 // terms, shift)
                    assert torch.equal(result, expected * (terms**2 if mode == 0 else terms))
