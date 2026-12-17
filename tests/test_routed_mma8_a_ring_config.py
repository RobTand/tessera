"""Build-scoped MMA8 activation ring (tessera#739) and B-fragment prefetch controls.

CPU checks are not CUDA proof."""
import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tessera import routed_fused as rf
from tessera.errors import GrammarError

ENV = "TESSERA_ROUTED_FUSED_MMA8_A_RING"
PREFETCH = "TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH"
ATTR = {ENV: "MMA8_A_RING", PREFETCH: "MMA8_GATE_UP_B_PREFETCH"}
DEFINE = "-D" + ENV + "="
KERNEL = Path(rf.__file__).parent / "serving" / rf.SOURCE


def fresh(monkeypatch, value=None, env=ENV):
    if value is None:
        monkeypatch.delenv(env, raising=False)
    else:
        monkeypatch.setenv(env, value)
    name = "tessera._mma8_build_control"
    spec = importlib.util.spec_from_file_location(name, rf.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def kernel_choices():
    """The ring choices the kernel's own static_assert admits."""
    text = KERNEL.read_text()
    lo, hi = re.search(r"TESSERA_ROUTED_FUSED_MMA8_A_RING >= (\d+) && TESSERA_ROUTED_FUSED_MMA8_A_RING <= (\d+)",
                       text).groups()
    return [str(v) for v in range(int(lo), int(hi) + 1)]


def test_default_is_off_and_layout_is_the_published_one(monkeypatch):
    module = fresh(monkeypatch)
    assert module.MMA8_A_RING == 0
    assert module.SMEM_FIXED_MMA8 == {0: 47_312, 1: 47_312, 2: 30_736}
    assert DEFINE + "0" in module._cflags("sm_121", True, True)


@pytest.mark.parametrize("env,value,want", [(ENV, value, int(value)) for value in kernel_choices()]
                         + [(PREFETCH, None, 0), (PREFETCH, "0", 0), (PREFETCH, "1", 1)])
def test_build_selection_is_explicit_and_frozen(monkeypatch, env, value, want):
    module = fresh(monkeypatch, value, env)
    assert getattr(module, ATTR[env]) == want
    monkeypatch.setenv(env, "0" if want else "1")
    assert f"-D{env}={want}" in module._cflags("sm_121", True, True)


@pytest.mark.parametrize("env,value", [(ENV, v) for v in ["", "2", "3", "-1", "true", "01"]]
                         + [(PREFETCH, v) for v in ["", "2", "-1", "true", "01"]])
def test_unknown_build_choice_refused_before_compile(monkeypatch, env, value):
    with pytest.raises(GrammarError, match=env):
        fresh(monkeypatch, value, env)


@pytest.mark.parametrize("fp8,mma8,fp4", [(False, False, False), (True, False, False),
                                       (True, False, True)])
def test_other_family_compile_flags_and_layout_unchanged(monkeypatch, fp8, mma8, fp4):
    off, on = fresh(monkeypatch, "0"), fresh(monkeypatch, "1")
    assert not any(flag.startswith(DEFINE) for flag in on._cflags("sm_121", fp8, mma8, fp4))
    assert on.SMEM_FIXED == off.SMEM_FIXED
    for bm in (on.BM, on.BM_WIDE):
        assert on.a_region_bytes(bm) == off.a_region_bytes(bm)
    monkeypatch.delenv(ENV)
    prefetch = fresh(monkeypatch, "1", PREFETCH)
    assert not any(flag.startswith(f"-D{PREFETCH}=") for flag in prefetch._cflags("sm_121", fp8, mma8, fp4))


@pytest.mark.parametrize("value", [v for v in kernel_choices() if v != "0"])
def test_ring_moves_the_mma8_layout_by_its_stages(monkeypatch, value):
    """The ring is WORD_STAGES raw tiles of ``bm`` one-byte rows, after the A tiles."""
    off, on = fresh(monkeypatch, "0"), fresh(monkeypatch, value)
    for bm in (on.BM, on.BM_WIDE):
        ring = on.WORD_STAGES * bm * on.BK
        assert on.a_region_bytes(bm, mma8=True) - off.a_region_bytes(bm, mma8=True) == ring
        for mode in (0, 2):
            for sw in (4, 8, 12, 16):
                assert on.launch_smem_bytes(mode, sw, mma8=True, bm=bm) \
                    == off.launch_smem_bytes(mode, sw, mma8=True, bm=bm) + ring
                # three word stages still fit, so the ring has its stages
                assert on.word_stages(mode, sw, mma8=True) == on.WORD_STAGES
                assert on.launch_smem_bytes(mode, sw, mma8=True, bm=bm) <= on.SM121_MAX_DYNAMIC_SMEM


def native_metadata(module, **compiled):
    # These stand for compiled attributes only. No fake CUDA numerical execution.
    lib = SimpleNamespace(
        BM=module.BM, BN=module.BN, HALF=module.HALF, BK=module.BK,
        DENSE_ROW_QUANTUM=module.DENSE_ROW_QUANTUM, RATE_MIN=module.RATE_MIN,
        ROUTED_RATE_MAX=module.RATE_MAX, RATE_MAX=module.DENSE_RATE_MAX["e4m3"],
        SLOT_WORDS_MAX=module.slot_words_for_rate(module.DENSE_RATE_MAX["e4m3"]),
        BDESC_INTS=module.BDESC_INTS, WINDOW_BITS=module.WINDOW_BITS,
        FAMILY_FP8=True, FAMILY_MMA8=True,
        PAIRED_K32_BUILD=module._paired_k32_build_enabled(True),
        STAGES=module.STAGES, MAX_ROLES=module.MAX_ROLES,
        WORD_STAGES=module.WORD_STAGES,
        WORD_STAGES_MIN=module.WORD_STAGES_MIN,
        SMEM_FIXED_GATE_UP=module.SMEM_FIXED_MMA8[0],
        SMEM_FIXED_DOWN=module.SMEM_FIXED_MMA8[2], BM_WIDE=module.BM_WIDE,
        SHARED_TABLE_LAYOUT=module.SHARED_TABLE_LAYOUT, INDEXED_TABLE_LAYOUT=module.INDEXED_TABLE_LAYOUT,
        BM_T2=module.BM_T2,
        A_REGION_BYTES_WIDE=module.a_region_bytes(module.BM_WIDE, mma8=True),
        HAS_WIDE_GATE_UP=module.has_width("e4m3mma", 0, module.BM_WIDE),
        HAS_WIDE_DOWN=module.has_width("e4m3mma", 2, module.BM_WIDE),
        GATE_UP_RATE_MAX=max(module.routed_lane_rates("e4m3mma")),
        MMA8_GATE_UP_B_PREFETCH=bool(module.MMA8_GATE_UP_B_PREFETCH),
        MMA8_A_RING=module.MMA8_A_RING,
        **dict(module.library_abi("sm_121")))
    vars(lib).update(compiled)
    return lib


@pytest.mark.parametrize("env,want,have", [(ENV, 0, 1), (ENV, 1, 0), (ENV, 1, None), (ENV, 0, None),
                                           (PREFETCH, 0, 1), (PREFETCH, 1, 0)])
def test_wrong_compiled_schedule_refused(monkeypatch, env, want, have):
    monkeypatch.setenv("TESSERA_PLATFORM_TOKEN", "sm_121")
    module = fresh(monkeypatch, str(want), env)
    lib = native_metadata(module, **{ATTR[env]: have})
    monkeypatch.setattr(module, "build_library", lambda *args: lib)
    with pytest.raises(GrammarError, match=ATTR[env]):
        module._ext("e4m3mma")


@pytest.mark.parametrize("env,value", [(ENV, v) for v in kernel_choices()] + [(PREFETCH, "0"), (PREFETCH, "1")])
def test_matching_compiled_schedule_admitted(monkeypatch, env, value):
    monkeypatch.setenv("TESSERA_PLATFORM_TOKEN", "sm_121")
    module = fresh(monkeypatch, value, env)
    lib = native_metadata(module, **{ATTR[env]: int(value)})
    monkeypatch.setattr(module, "build_library", lambda *args: lib)
    assert module._ext("e4m3mma") is lib
