"""Production owners on CPU tensors; these checks do not qualify GPU numerics."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from tessera import kernel_window_gemv as kw
from tessera import routed_fused as rf
from tessera.errors import GrammarError

from piece_major_reader_boundaries_support import LEGACY, PM, prepared, unit


def bomb(*args, **kwargs):
    raise AssertionError("allocation/build/launch reached before layout refusal")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
    for key in ("TESSERA_ROUTED_PIECE_MAJOR", "TESSERA_ROUTED_FUSED",
                "TESSERA_DENSE_FUSED", "TESSERA_FUSED_E4M3_MMA"):
        monkeypatch.delenv(key, raising=False)
    from tessera.serving import flags
    flags.reset_for_tests()
    yield
    flags.reset_for_tests()


def bundle(family="e4m3", layout=LEGACY, cols=128, rate=4):
    from tessera.window_gemm_grouped import prepare_grouped_window_gemm
    b = prepare_grouped_window_gemm([unit(family, layout, cols=cols, rate=rate)] * 2, quantizer=None)
    # CUDA metadata only: tensor-content checks remain real CPU operations.
    return SimpleNamespace(**{**vars(b), "quantizer": "native"}, device=torch.device("cuda"))


@pytest.mark.parametrize("layout", [PM, "unknown"])
def test_gemv_argument_boundary_refuses(layout):
    u = unit()
    u.rep.word_layout = layout
    with pytest.raises(GrammarError, match="word order"):
        kw._op_args(u)


@pytest.mark.parametrize("layout", [PM, "unknown"])
def test_dense_triton_call_refuses_before_allocation(monkeypatch, layout):
    b = dataclasses.replace(prepared("value"), word_layout=layout)
    x = torch.zeros(1, b.cols, dtype=torch.bfloat16)
    monkeypatch.setattr(torch, "empty", bomb)
    with pytest.raises(GrammarError, match="word order"):
        b(x)


@pytest.mark.parametrize("layout", [PM, "unknown"])
def test_fused_dense_preparation_refuses_before_build(monkeypatch, layout):
    b = SimpleNamespace(**{**vars(prepared()), "word_layout": layout}, device=torch.device("cuda"))
    monkeypatch.setattr(rf, "_ext", bomb)
    with pytest.raises(GrammarError, match="word order"):
        rf.prepare_dense_role(b)


@pytest.mark.parametrize("lane", ["triton", "fused"])
def test_dense_module_refuses_before_customop_tag_loss(lane):
    from tessera.serving.native_window import PreparedDenseNativeModule
    b = prepared(layout=PM)
    role = SimpleNamespace(name="gate", rows=b.rows, bundle=b)
    with pytest.raises(GrammarError, match="word order"):
        PreparedDenseNativeModule([role], rows=b.rows, columns=b.cols,
                                  device=b.device, family=b.family, lane=lane,
                                  fused_roles=[SimpleNamespace(rows=b.rows)] if lane == "fused" else None)


def test_legacy_dense_module_reaches_customop(monkeypatch):
    from tessera.serving import native_window as nw
    b = prepared()
    role = SimpleNamespace(name="gate", rows=b.rows, bundle=b)
    module = nw.PreparedDenseNativeModule([role], rows=b.rows, columns=b.cols,
                                         device=b.device, family=b.family)
    calls = []
    def op(*args):
        calls.append(args)
        return torch.zeros(1, b.rows, dtype=torch.bfloat16)
    monkeypatch.setattr(nw, "_window_gemm_dense", op)
    module.apply(torch.zeros(1, b.cols, dtype=torch.bfloat16))
    assert len(calls) == 1 and calls[0][2] is b.words


@pytest.mark.parametrize("family", ["value", "e4m3"])
def test_routed_positive_controls(monkeypatch, family):
    monkeypatch.setattr(rf, "smem_reason", lambda *a: None)
    monkeypatch.setattr(rf, "_ext", bomb)
    b = bundle(family)
    assert rf.fused_routed_window_supported(b, b, b) is None
    if family == "e4m3":
        b.word_layout = PM
        assert rf.fused_routed_window_supported(b, b, b) is None


@pytest.mark.parametrize("rate", [8, 9, 14])
def test_value_rates_above_8_are_admitted_only_with_one_gate_up_table(monkeypatch, rate):
    """Rate 8's gate/up launch holds both tables; at rates 9..14 it holds one,
    so a stack whose gate and up tables differ is refused by name before any
    build or launch, and one whose gate and up read one table is admitted."""
    monkeypatch.setattr(rf, "smem_reason", lambda *a: None)
    monkeypatch.setattr(rf, "_ext", bomb)
    b = bundle("value", rate=rate)
    assert rf.fused_routed_window_supported(b, b, b) is None
    table = b.table_all.clone()
    table.view(torch.int16)[:, 7] ^= -32768
    why = rf.fused_routed_window_supported(b, SimpleNamespace(**{**vars(b), "table_all": table}), b)
    assert why is None if rate == 8 else "gate and up must read one table" in why, (rate, why)


@pytest.mark.parametrize("family,layout,mma,reason", [
    ("value", PM, "e4m3", "E4M3 family"),
    ("e4m3", PM, "f16", "MMA E4M3"),
    ("e4m3", "unknown", "e4m3", "unknown word layout"),
])
def test_routed_refusal_reaches_layout_gate(monkeypatch, family, layout, mma, reason):
    b = bundle(family)
    b.word_layout = layout
    monkeypatch.setenv("TESSERA_FUSED_E4M3_MMA", mma)
    monkeypatch.setattr(rf, "_ext", bomb)
    monkeypatch.setattr(rf, "smem_reason", bomb)
    assert reason in rf.fused_routed_window_supported(b, b, b)


def test_routed_mixed_tags_refused(monkeypatch):
    a, b = bundle(), bundle(layout=PM)
    monkeypatch.setattr(rf, "_ext", bomb)
    assert "disagree" in rf.fused_routed_window_supported(a, a, b)




@pytest.mark.parametrize("layout", [PM, "unknown"])
def test_e2m1_dense_refuses_before_build(monkeypatch, layout):
    from tessera import routed_fused_e2m1 as fe
    monkeypatch.setattr(fe, "_ext", bomb)
    u = SimpleNamespace(rep=dataclasses.replace(unit(cols=256).rep, word_layout=layout),
                        window_bits=14, arity=2, cols=256, rows=256)
    with pytest.raises(GrammarError, match="word order"):
        fe.prepare_dense_role(u, 1.0)


@pytest.mark.parametrize("layout", [PM, "unknown"])
def test_e2m1_routed_refuses_layout(monkeypatch, layout):
    from tessera import routed_fused_e2m1 as fe
    monkeypatch.setattr(fe, "_ext", bomb)
    monkeypatch.setattr(fe, "smem_reason", bomb)
    b = e2m1_bundle()
    b.word_layout = layout
    assert "word order" in fe.fused_routed_e2m1_supported(b, b, b)


def e2m1_bundle():
    b = bundle(cols=256)
    b.family, b.rows = "e2m1", 256
    b.scale_plane_all = torch.zeros(2, 256 * 256 // 32, dtype=torch.uint8)
    b.scale_lut_all = torch.zeros(2, 16, dtype=torch.uint8)
    b.global_all = torch.ones(2)
    return b




def intake(family, library=None):
    from tessera.serving import moe_route as mr
    from tessera.serving.scheme import TESSERA_BF16, TESSERA_FP8
    name = TESSERA_BF16 if family == "value" else TESSERA_FP8
    def group(*roles):
        return dict(columns=128, rows=128 * len(roles), roles=[[r, 128] for r in roles],
                    q256=1024, wire_stride=4)
    scheme = dict(family=name, grid="BF16" if family == "value" else "E4M3",
                  body="WINDOW", plane="CHANNEL", experts=2, expert_ids=[0, 1],
                  expert_classes=[{'start': 0, 'end': 2, 'q256': {'w13': [1024, 1024], 'w2': [1024]}}],
                  groups=dict(w13=group("gate_proj", "up_proj"), w2=group("down_proj")))
    if library is not None:
        scheme["native_library"] = library
    target = "layer45" if family == "value" else "layer10"
    return mr._RankLocalPackedIntake(mr.validate_tessera_moe_scheme(scheme, target), target,
                                     torch.device("cuda"), 0, 1)


@pytest.mark.parametrize("family,optin,mma,expected", [
    ("e4m3", None, "e4m3", PM), ("e4m3", "", "e4m3", PM),
    ("e4m3", "1", "e4m3", PM), ("e4m3", "0", "e4m3", LEGACY),
    ("e4m3", None, "f16", LEGACY), ("value", None, "e4m3", LEGACY),
    ("e4m3", "1", "f16", LEGACY), ("value", "1", "e4m3", LEGACY),
    ("e4m3", None, "auto", LEGACY),
])
@pytest.mark.parametrize("change_environment", [False, True])
def test_actual_intake_finish_and_history(monkeypatch, family, optin, mma, expected,
                                         change_environment):
    from tessera.serving import moe_route as mr
    if optin is None:
        monkeypatch.delenv(mr.ENV_PIECE_MAJOR, raising=False)
    else:
        monkeypatch.setenv(mr.ENV_PIECE_MAJOR, optin)
    monkeypatch.setenv("TESSERA_FUSED_E4M3_MMA", mma)
    u = unit(family)
    def repack(blob, role, plan, target, **kwargs):
        assert kwargs["family"] == family and kwargs["device"].type == "cuda"
        return role["roles"][0][0], u
    monkeypatch.setattr(mr, "_compact_expert_units", repack)
    monkeypatch.setattr(rf, "_ext", bomb)
    owner = intake(family, "e4m3" if family == "e4m3" and mma in ("auto", "f16") else None)
    load_device = torch.device("cuda:1" if mma == "auto" else "cuda")
    if mma == "auto":
        monkeypatch.setattr(torch.cuda, "get_device_capability",
                            lambda device: (8, 6) if device == load_device else (12, 1))
    for e in range(2):
        for group, count in (("w13", 2), ("w2", 1)):
            for i in range(count):
                owner.load(group, i, e, torch.zeros(4, dtype=torch.uint8), device=load_device)
        if change_environment:
            # A loaded owner keeps its decision even if later callbacks see
            # different process settings. The adapter separately admits its
            # frozen words against the reader selected at construction.
            monkeypatch.setenv(mr.ENV_PIECE_MAJOR, "0" if expected == PM else "1")
            monkeypatch.setenv("TESSERA_FUSED_E4M3_MMA", "e4m3")
    pointers = {part: slot["words"].data_ptr()
                for axis in owner.axis.values() for part, slot in axis._slots.items()}
    before = owner.resident_bytes()
    bundles = owner.finish(torch.full((2, 2), 4), torch.full((2,), 4))
    assert bundles.word_layout == expected and owner.axis == {} and owner._scratch == {}
    # finish adds only the existing word/run offsets, never a second body.
    offsets = sum(t.numel() * t.element_size()
                  for b in (bundles.gate, bundles.up, bundles.down)
                  for t in (b.word_off, b.run_off))
    assert bundles.resident_bytes() == before + offsets
    want = u.rep.words if expected == LEGACY else u.rep.with_word_layout(PM).words
    for role in ("gate", "up", "down"):
        b = getattr(bundles, role)
        assert b.word_layout == expected and b.words_all.data_ptr() == pointers[role + "_proj"]
        assert torch.equal(b.words_all, want.expand(2, -1))
        assert torch.equal(b.init_all, u.permuted_start_state().expand(2, -1))
        assert torch.equal(b.has_init, torch.ones(2, dtype=torch.int32))


def test_cpu_load_refuses_before_repacking(monkeypatch):
    from tessera.serving import moe_route as mr
    monkeypatch.setattr(mr, "_compact_expert_units", bomb)
    with pytest.raises(ValueError, match="requires a CUDA load device"):
        intake("e4m3").load("w13", 0, 0, torch.zeros(4, dtype=torch.uint8), device="cpu")


@pytest.mark.parametrize("declared", [None, "e4m3mma"])
def test_ampere_load_refuses_unpriced_widening(monkeypatch, declared):
    from tessera.serving import moe_route as mr

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 6))
    monkeypatch.setattr(mr, "_compact_expert_units", bomb)
    monkeypatch.setenv(mr.ENV_PIECE_MAJOR, "0")
    owner = intake("e4m3", declared)
    with pytest.raises(ValueError, match="layer10.*native_library.*e4m3mma.*1-byte.*e4m3.*2-byte.*--target-platform sm_86"):
        owner.load("w13", 0, 0, torch.zeros(4, dtype=torch.uint8), device="cuda")


def test_cpu_library_refusal_names_device_and_setting():
    with pytest.raises(ValueError, match=r"cpu with TESSERA_FUSED_E4M3_MMA=auto") as error:
        rf.library_for_device("e4m3", torch.device("cpu"), target="layer10", native_library="e4m3")
    assert "--target-platform" not in str(error.value)
    assert "None" not in str(error.value)
