"""A ROCm build is offered the fused window Viterbi when every device is wave32.

``torch.cuda`` is how a ROCm build spells HIP, so the two questions
``fused_available`` used to ask -- is there a CUDA device, does ``triton``
import -- both answer yes on an AMD board.  Before tessera#481 ``_mul`` was
NVPTX inline asm only, the Triton JIT aborted on gfx1201 with ``couldn't
allocate output register for constraint 'f'`` (a backend fatal, tessera#472),
and ``fused_available`` refused every HIP build.  ``_build_mul`` now compiles
the AMDGCN ``v_mul_f32`` on a ROCm build, and on gfx1201 the fused paths are
the reference bit for bit.  The native kernels index lanes as ``tid & 31``
and no wave64 device has a receipt, so a wave64 device is still refused and
the encoder takes the reference Viterbi there.

These tests run everywhere, including on a CPU-only box: the ROCm build is
spelled entirely by ``torch.version.hip``, ``torch.cuda.is_available`` and
the device properties, so all are monkeypatched rather than required.
"""
import sys
import types

import pytest
import torch

from tessera import encode as enc
from tessera.window_viterbi import _MUL_ASM_HIP, _MUL_ASM_NVPTX, _mul_asm, fused_available


def _pretend_device(monkeypatch, hip, warps=(32,)):
    """A box with ``len(warps)`` devices of those wave sizes and a ``triton``."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(warps))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: types.SimpleNamespace(warp_size=warps[i], gcnArchName="gfx1201"))
    if "triton" not in sys.modules:
        monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))


@pytest.mark.parametrize("hip,warps,offered", [
    ("7.2.4", (32,), True),
    ("7.2.4", (32, 32), True),
    ("7.2.4", (64,), False),
    ("7.2.4", (32, 64), False),
    (None, (32,), True),
])
def test_the_fused_path_is_offered_on_cuda_and_on_wave32_hip(monkeypatch, hip, warps, offered):
    _pretend_device(monkeypatch, hip, warps)
    assert fused_available() is offered


@pytest.mark.parametrize("hip,warps,fused", [("7.2.4", (32,), True), ("7.2.4", (64,), False), (None, (32,), True)])
def test_the_encoder_selects_fused_exactly_where_it_is_offered(monkeypatch, hip, warps, fused):
    """The selection site, not just the predicate, and no environment variable in it.

    ``encode.viterbi_window`` selects the fused path on
    ``targets.is_cuda and fused_available() and wanted``.  ``is_cuda`` is made
    true so the first conjunct cannot decide, and the fused entry point is
    replaced by one that records the call.  Where the fused path is refused
    the body runs the reference on CPU tensors, which is the wave64 fallback.
    """
    _pretend_device(monkeypatch, hip, warps)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    reached = []

    def _record(targets, vectors, window_bits, rate, **kwargs):
        reached.append(rate)
        return torch.zeros(targets.shape, dtype=torch.long), 0.0

    monkeypatch.setattr("tessera.window_viterbi.viterbi_window_fused", _record)
    torch.manual_seed(472)
    # vectors is [2 ** window_bits, arity]: one reconstruction per state.
    targets = torch.randn(4, 8)
    vectors = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
    states, sse = enc.viterbi_window(targets, vectors, 4, 1, chunk=8)
    assert reached == ([1] if fused else [])
    assert states.shape == (4, 8) and sse >= 0.0


def test_the_hip_build_selects_the_amdgcn_spelling(monkeypatch):
    """The backend question has one home, and HIP answers the GCN spelling.

    ``_mul_asm`` is what ``_build`` splices into ``_mul``; on a ROCm build it
    must answer the AMDGCN lane multiply under that backend's register class,
    never the NVPTX template whose ``"f"`` constraint aborts the Triton JIT on
    gfx1201.  ``tests/csrc/check_hip_producer_isa.py --triton-cache`` audits
    the code objects that spelling compiles to.
    """
    monkeypatch.setattr(torch.version, "hip", "7.2.4", raising=False)
    assert _mul_asm() == _MUL_ASM_HIP
    assert _mul_asm() != _MUL_ASM_NVPTX
    template, constraints = _mul_asm()
    assert "v_mul_f32" in template
    assert "mul.f32" not in template


def test_the_cuda_build_keeps_the_nvptx_spelling(monkeypatch):
    """The default path's multiply is byte-pinned: these are the literals the
    shipped kernel compiled with, and an edit that moves them moves the
    rounding contract in ``window_viterbi``'s docstring."""
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _mul_asm() == ("mul.f32 $0, $1, $2;", "=f,f,f")
    assert _MUL_ASM_NVPTX == ("mul.f32 $0, $1, $2;", "=f,f,f")


def test_all_encoder_builds_select_the_target_multiply(monkeypatch):
    from tessera import lut_fused, tcq_fused, window_viterbi

    calls = []
    language = types.ModuleType("triton.language")
    language.constexpr = object()
    language.float32 = object()
    language.inline_asm_elementwise = lambda asm, constraints, *args, **kw: calls.append((asm, constraints))

    def jit(fn=None, **kwargs):
        if fn is None:
            return jit
        if fn.__name__ == "_mul":
            fn(1.0, 2.0)
        return fn

    triton = types.ModuleType("triton")
    triton.language, triton.jit = language, jit
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    for version, expected in ((None, ("mul.f32 $0, $1, $2;", "=f,f,f")),
                              ("7.2", ("v_mul_f32 $0, $1, $2;", "=v,v,v"))):
        monkeypatch.setattr(torch.version, "hip", version)
        selected = {}
        for encoder in (window_viterbi, tcq_fused, lut_fused):
            calls.clear()
            encoder._build()
            selected[encoder.__name__] = list(calls)
        assert all(ops == [expected] for ops in selected.values()), selected


def test_a_rocm_torch_gets_a_plain_tcq_readiness_event(monkeypatch):
    """A ROCm torch takes ``Event(external=True)`` and then raises ``RuntimeError:
    External events are disallowed in rocm`` (gfx1201, torch 2.11.0+rocm7.2.4,
    tessera#481), so the TCQ tables keep a plain event there and an external one on CUDA."""
    from tessera import tcq_fused

    made = []

    def event(external=False):
        if external and torch.version.hip:
            raise RuntimeError("External events are disallowed in rocm")
        made.append(external)
        return object()

    monkeypatch.setattr(torch.cuda, "Event", event)
    monkeypatch.setattr(torch.version, "hip", "7.2.53211", raising=False)
    assert tcq_fused._make_ready_event()[1] is False and made == [False]
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert tcq_fused._make_ready_event()[1] is True and made == [False, True]
