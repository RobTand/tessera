"""A ROCm device is offered the fused producer paths when it is a wave32 gfx1201.

``torch.cuda`` is how a ROCm build spells HIP, so the two questions
``fused_available`` used to ask -- is there a CUDA device, does ``triton``
import -- both answer yes on an AMD board.  Before tessera#481 ``_mul`` was
NVPTX inline asm only, the Triton JIT aborted on gfx1201 with ``couldn't
allocate output register for constraint 'f'`` (a backend fatal, tessera#472),
and ``fused_available`` refused every HIP build.  ``_build_mul`` now compiles
the AMDGCN ``v_mul_f32`` on a ROCm build, and on gfx1201 the fused paths are
the reference bit for bit.  The native kernels index lanes as ``tid & 31``
and no wave64 device has a receipt, so a wave64 device is refused and the
encoder takes the reference Viterbi there.  gfx1151 compiles clean but no
gfx1151 device has run the kernels, so it is refused too.  Each device answers
for itself: beside a wave64 board, a gfx1201 keeps its fused path.

These tests run everywhere, including on a CPU-only box: the ROCm build is
spelled entirely by ``torch.version.hip``, ``torch.cuda.is_available`` and
the device properties, so all are monkeypatched rather than required.

Triton launches on the current device and that device's current stream, not
on the device of the pointers it receives.  When the current device is
``cuda:0`` and the targets are on ``cuda:1``, every launch must still run on
``cuda:1``, so each fused path holds ``torch.cuda.device(targets.device)``
across its Triton launches; the native kernels take their own ``CUDAGuard``.
The launch tests make ``torch.cuda.device`` a stack that starts at ``cuda:0``,
record each Triton launch, and put the tensors on ``meta``, which stands in for
``cuda:1``: a device that is not the current one.
"""
import contextlib
import sys
import types

import pytest
import torch

from tessera import encode as enc
from tessera import tcq_fused, window_viterbi
from tessera.alphabet import SERIALISABLE_GRIDS
from tessera.trellis import ConvCode
from tessera.window_viterbi import _MUL_ASM_HIP, _MUL_ASM_NVPTX, _mul_asm, fused_available


GFX1201, GFX1151, GFX942 = ("gfx1201", 32), ("gfx1151", 32), ("gfx942:sramecc+:xnack-", 64)


def _pretend_device(monkeypatch, hip, devices=(GFX1201,), current=0):
    """A box with one device per ``(gcnArchName, warp_size)``, device ``current`` current, and a ``triton``."""
    def index(device):
        device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device or "cuda")
        return current if device.index is None else device.index

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(devices))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: types.SimpleNamespace(
        gcnArchName=devices[index(device)][0], warp_size=devices[index(device)][1]))
    if "triton" not in sys.modules:
        monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))


@pytest.mark.parametrize("hip,devices,offered", [
    ("7.2.4", (GFX1201,), True),
    ("7.2.4", (("gfx1201:sramecc-:xnack-", 32),), True),     # target features are not the architecture
    ("7.2.4", (GFX1201, GFX1201), True),
    ("7.2.4", (GFX1151,), False),                             # compiled, never run against the reference
    ("7.2.4", (GFX942,), False),
    (None, (GFX1201,), True),
])
def test_the_fused_path_is_offered_on_cuda_and_on_a_qualified_hip_device(monkeypatch, hip, devices, offered):
    _pretend_device(monkeypatch, hip, devices)
    assert fused_available() is offered


@pytest.mark.parametrize("current,offered", [(0, True), (1, False)])
def test_each_device_of_a_mixed_box_answers_for_itself(monkeypatch, current, offered):
    """A gfx1201 beside a wave64 gfx942: the current device answers, and so does each device named."""
    _pretend_device(monkeypatch, "7.2.4", (GFX1201, GFX942), current=current)
    assert fused_available() is offered
    named = (0, 1, torch.device("cuda", 0), torch.device("cuda", 1))
    assert [fused_available(device) for device in named] == [True, False, True, False]


@pytest.mark.parametrize("hip,devices,fused", [("7.2.4", (GFX1201,), True), ("7.2.4", (GFX942,), False),
                                               ("7.2.4", (GFX1151,), False), (None, (GFX1201,), True)])
def test_the_encoder_selects_fused_exactly_where_it_is_offered(monkeypatch, hip, devices, fused):
    """The selection site, not just the predicate, and no environment variable in it.

    ``encode.viterbi_window`` selects the fused path on
    ``targets.is_cuda and fused_available(device) and wanted``.  ``is_cuda`` is made
    true so the first conjunct cannot decide, and the fused entry point is
    replaced by one that records the call.  Where the fused path is refused
    the body runs the reference on CPU tensors, which is the wave64 and
    gfx1151 fallback.
    """
    _pretend_device(monkeypatch, hip, devices)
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
    gfx1201.  ``tests/csrc/check_hip_producer_isa.py --triton-hsaco`` audits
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


class Kernel:
    def __init__(self, launches, name):
        self.launches, self.name = launches, name

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(
            (self.name, current[-1], {a.device for a in args if isinstance(a, torch.Tensor)}))


class Stream:
    def __init__(self, device=None):
        pass

    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass


class Event:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


class Graph:
    def replay(self):
        pass


current = []


@pytest.fixture
def launches(monkeypatch):
    """The launches made under a current device that starts at ``cuda:0``."""
    current[:] = [torch.device("cuda", 0)]

    @contextlib.contextmanager
    def device(index):
        current.append(torch.device(index))
        try:
            yield
        finally:
            current.pop()

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: types.SimpleNamespace(warp_size=32))
    for name, value in (("current_stream", lambda device=None: Stream()), ("Stream", Stream), ("Event", Event),
                        ("stream", lambda stream: contextlib.nullcontext()), ("CUDAGraph", Graph),
                        ("graph", lambda *args, **kwargs: contextlib.nullcontext())):
        monkeypatch.setattr(torch.cuda, name, value)
    pytest.importorskip("triton")       # the launch code reads triton.cdiv; meta ops import torch._dynamo
    for module in (window_viterbi, tcq_fused):
        monkeypatch.setattr(module, "_cuda_ext", lambda device: None)
    monkeypatch.setattr(window_viterbi, "_L2_BUDGET", 1 << 20)
    recorded = []
    monkeypatch.setattr(window_viterbi, "_kernels", lambda: types.SimpleNamespace(
        **{name: Kernel(recorded, name) for name in ("step", "final", "traceback")}))
    monkeypatch.setattr(tcq_fused, "_kernels", lambda: tuple(
        Kernel(recorded, name) for name in ("minima", "forward", "traceback")))
    yield recorded
    window_viterbi.window_plan_cache_clear()
    assert current == [torch.device("cuda", 0)], "a launch left its device current"


def on_targets_device(recorded, targets):
    """Every launch saw only its targets' device, and that device was current."""
    assert recorded and all(now == targets.device and devices == {targets.device}
                            for _, now, devices in recorded), recorded


@pytest.mark.parametrize("graph", ["0", "1"])
def test_every_window_launch_runs_on_the_targets_device(monkeypatch, launches, graph):
    monkeypatch.setenv("TESSERA_WINDOW_GRAPH", graph)
    targets = torch.empty(4, 8, device="meta")
    vectors = torch.empty(1 << 4, 1, device="meta")
    states, sse = window_viterbi.viterbi_window_fused(targets, vectors, 4, 1, chunk=8, want_sse=False)
    assert states.shape == (4, 8) and sse is None
    steps = ["step", "final"] * (2 if graph == "1" else 1)    # a capture warms, then records
    assert [name for name, _, _ in launches] == [*steps, "traceback"]
    on_targets_device(launches, targets)


def test_every_tcq_launch_runs_on_the_targets_device(launches):
    forest = enc.build_forest(7, grid=[g for g in SERIALISABLE_GRIDS.values() if g.name == "E2M1x2"][0])
    targets = torch.empty(4 * forest.grid.arity, 3, device="meta")
    anchors, bits, sse = tcq_fused.viterbi_columns_fused(targets, None, forest, ConvCode(), 0, 2, want_sse=False)
    assert anchors.shape == bits.shape == (4, 3) and sse is None
    assert [name for name, _, _ in launches] == ["minima", "forward", "traceback"]
    on_targets_device(launches, targets)
