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
``cuda:1``: a device that is not the current one.  The captured TCQ trellis
(``encode._TCQPlan``) and the captured window Viterbi
(``window_viterbi._WindowPlan``) make their streams and graphs on the current
device too, so their capture and replay tests log each CUDA call with the
device that was current when it was made (tessera#2965).  They also make each
step of a capture raise, and check what the caller gets back: its own stream,
and a plan that it can run eagerly, or no plan.
"""
import contextlib
import sys
import types

import pytest
import torch

from tessera import encode as enc
from tessera import lut_fused, tcq_fused, window_viterbi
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


def test_lut_swaps_follow_device_support_across_releases_and_allocators(monkeypatch):
    t = torch.ones(200)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    for hip, device, release, offered in [
        ("7.2", GFX1201, "2.11.0+rocm7.2", True),
        ("7.2", GFX942, "2.11.0+rocm7.2", False),
        (None, GFX1201, "2.12.0+cu130", True),
        (None, GFX1201, "2.14.0+cu130", True),
    ]:
        _pretend_device(monkeypatch, hip, (device,))
        monkeypatch.setattr(torch, "__version__", release)
        reason = lut_fused.lut_swap_refusal(t, t, t[:16], t[:119])
        assert (reason is None) == offered, reason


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
def cuda0(monkeypatch):
    """``torch.cuda.device`` as a stack whose current device is ``cuda:0`` before and after the test."""
    current[:] = [torch.device("cuda", 0)]

    @contextlib.contextmanager
    def device(index):
        current.append(torch.device(index))
        try:
            yield
        finally:
            current.pop()

    monkeypatch.setattr(torch.cuda, "device", device)
    yield
    assert current == [torch.device("cuda", 0)], "a launch left its device current"


@pytest.fixture
def launches(monkeypatch, cuda0):
    """The launches made under a current device that starts at ``cuda:0``."""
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


class Held:
    """A plan buffer on the plan's device: it logs each stream it is recorded on."""
    is_cuda = True

    def __init__(self, log):
        self.log = log

    def record_stream(self, stream):
        self.log("record_stream", stream.name)


@pytest.fixture
def stubs(monkeypatch, cuda0):
    """The CUDA calls of a plan's capture on ``cuda:1`` with ``cuda:0`` current, as a log.

    Each entry is ``(call, current device, argument)``, and a stream is logged
    by name: ``main`` is the caller's, ``warm`` each one made.  The stubs take
    each call with or without a device, so a call that does not bind the plan's
    device is logged under ``cuda:0`` instead of raising.  The graph stub
    keeps the order of PyTorch 2.11's ``torch.cuda.graph``: it selects the
    capture stream before ``capture_begin``, and the previous stream again only
    after ``capture_end`` returns.  A logged call that is a key of ``faults``
    then raises its value.
    """
    calls, faults = [], {}

    def log(name, detail=None):
        calls.append((name, current[-1], detail))
        if (name, detail) in faults:
            raise faults[name, detail]

    class Stream:
        name = "warm"

        def __init__(self, device=None):
            log("Stream", self.name)

        def wait_stream(self, other):
            log("wait", (self.name, other.name))

        def synchronize(self):
            log("synchronize", self.name)

        def wait_event(self, event):
            log("wait_event", self.name)

    class Event:
        def record(self, stream):
            log("record", stream.name)

        def synchronize(self):
            log("synchronize", "done")

    class Graph:
        def __init__(self):
            log("CUDAGraph")

        def replay(self):
            log("replay", now[0].name)

    class graph:
        def __init__(self, cuda_graph, stream=None, capture_error_mode="global"):
            log("graph", (stream.name, capture_error_mode))
            self.stream = stream

        def __enter__(self):
            self.previous, now[0] = now[0], self.stream
            log("capture_begin")

        def __exit__(self, *exc):
            log("capture_end")
            now[0] = self.previous

    @contextlib.contextmanager
    def stream(selected):
        log("stream", selected.name)
        previous, now[0] = now[0], selected
        try:
            yield
        finally:
            now[0] = previous

    main = object.__new__(Stream)
    main.name = "main"
    now = [main]
    for name, value in (("current_stream", lambda device=None: log("current_stream") or now[0]), ("Stream", Stream),
                        ("stream", stream), ("CUDAGraph", Graph), ("graph", graph), ("Event", Event)):
        monkeypatch.setattr(torch.cuda, name, value)
    return types.SimpleNamespace(calls=calls, faults=faults, log=log, stream=lambda: now[0].name)


def make_plan(monkeypatch, stubs, cls, work, buffer):
    """A bare ``cls`` plan on ``cuda:1`` whose ``work`` logs the stream it is
    queued on, whose slot ``buffer`` holds a ``Held``, and whose other slots hold ``None``."""
    monkeypatch.setattr(cls, work, lambda plan: stubs.log("run", stubs.stream()))
    plan = object.__new__(cls)
    for name in cls.__slots__:
        setattr(plan, name, None)
    plan.device = torch.device("cuda", 1)
    setattr(plan, buffer, Held(stubs.log))
    stubs.plan = plan
    return stubs


@pytest.fixture
def tcq(monkeypatch, stubs):
    """A ``_TCQPlan``; ``run`` stands for the plan's ATen work, and ``bind`` logs its stream."""
    monkeypatch.setattr(enc._TCQPlan, "bind", lambda plan, targets, weights: stubs.log("bind", stubs.stream()))
    plan = make_plan(monkeypatch, stubs, enc._TCQPlan, "run", "cost_a").plan
    plan.anchors = plan.bits = torch.zeros(4, 3, dtype=torch.long)
    plan.cost = torch.zeros(3, 1)
    plan.end = torch.zeros(3, dtype=torch.long)
    plan.invalid = torch.zeros(3, dtype=torch.bool)
    yield stubs
    enc.tcq_plan_cache_clear()


@pytest.fixture
def window(monkeypatch, stubs):
    """A ``_WindowPlan``; ``one_batch`` stands for its kernels."""
    plan = make_plan(monkeypatch, stubs, window_viterbi._WindowPlan, "one_batch", "back").plan
    plan.done, plan.ctl, plan.desc = None, torch.zeros(3, dtype=torch.int32), torch.ones(1, 3, dtype=torch.int32)
    plan.descs, plan.width, plan.chunk, plan.owns_input = [(1, 1, 1)], 1, 8, True
    yield stubs
    window_viterbi.window_plan_cache_clear()


def graph_call(monkeypatch, plan, want_sse=False):
    """``viterbi_columns(impl="graph")`` with ``plan`` as the cached plan of the call's shape."""
    plans = enc._tcq_maps()[0]
    monkeypatch.setattr(enc, "_tcq_plan", lambda key, **kwargs: plans.setdefault(key, plan))
    forest = enc.build_forest(7, grid=[g for g in SERIALISABLE_GRIDS.values() if g.name == "E2M1x2"][0])
    targets = types.SimpleNamespace(device=plan.device, shape=(4 * forest.grid.arity, 3), dtype=torch.float32)
    return enc.viterbi_columns(targets, forest, ConvCode(), 0, span=2, impl="graph", want_sse=want_sse)


@pytest.mark.parametrize("kind", ["tcq", "window"])
def test_a_capture_makes_its_streams_and_graph_on_the_plans_device(request, kind):
    """With another device current the capture records nothing: ATen runs the
    plan's work on its tensors' device and that device's stream, not on the
    stream the capture opened, and a later replay returns the captured call's
    codes.  Each plan buffer is recorded on the warm stream before the warm-up
    writes it, so a plan dropped after a failed capture cannot free memory the
    warm stream is still writing."""
    plan = request.getfixturevalue(kind)
    plan.plan.capture(*(() if kind == "tcq" else (1,)))
    assert {now for _, now, _ in plan.calls} == {plan.plan.device}, plan.calls
    assert [(name, detail) for name, _, detail in plan.calls] == [
        ("current_stream", None), ("Stream", "warm"), ("wait", ("warm", "main")), ("record_stream", "warm"),
        ("stream", "warm"), ("run", "warm"), ("wait", ("main", "warm")), ("CUDAGraph", None), ("stream", "warm"),
        ("graph", ("warm", "thread_local")), ("capture_begin", None), ("run", "warm"), ("capture_end", None)]
    assert plan.stream() == "main" and plan.plan.graph is not None


@pytest.mark.parametrize("captured", [False, True])
def test_a_tcq_replay_runs_on_the_plans_device(tcq, captured):
    tcq.plan.graph = torch.cuda.CUDAGraph() if captured else None
    tcq.calls.clear()
    tcq.plan.replay()
    assert tcq.calls == [("replay" if captured else "run", tcq.plan.device, "main")]
    assert current == [torch.device("cuda", 0)]


def test_a_failed_tcq_warm_up_still_orders_the_callers_stream(tcq, monkeypatch):
    """The caller of a failed capture runs the plan eagerly on its own stream,
    over buffers the warm stream may still be writing, so its stream must wait
    for the warm one even when the warm-up raises."""
    tcq.faults["run", "warm"] = RuntimeError("warm-up")
    graph_call(monkeypatch, tcq.plan)
    cuda1 = tcq.plan.device
    assert tcq.calls[-3:] == [("run", cuda1, "warm"), ("wait", cuda1, ("main", "warm")), ("run", cuda1, "main")]
    assert tcq.plan.graph is None and not enc._tcq_maps()[0]


@pytest.mark.parametrize("fault", ["capture_begin", "capture_end"])
def test_a_failed_tcq_capture_gives_the_caller_its_stream_back(tcq, monkeypatch, fault):
    """``torch.cuda.graph`` selects the caller's stream again only after
    ``capture_end`` returns.  When ``capture_begin`` or ``capture_end`` raises,
    ``warm`` stays current unless an outer context restores it, and the eager
    fallback and every later call of the caller then run on ``warm``."""
    tcq.faults[fault, None] = RuntimeError(fault)
    graph_call(monkeypatch, tcq.plan)
    assert tcq.calls[-1] == ("run", tcq.plan.device, "main") and tcq.stream() == "main"
    assert tcq.plan.graph is None and not enc._tcq_maps()[0]


def test_a_tcq_capture_that_cannot_order_the_caller_drains_the_warm_stream(tcq, monkeypatch):
    """When ``current.wait_stream(warm)`` raises, the warm-up may still be
    writing the plan's buffers.  The eager fallback is safe only after ``warm``
    is drained."""
    tcq.faults["wait", ("main", "warm")] = RuntimeError("join")
    graph_call(monkeypatch, tcq.plan)
    cuda1 = tcq.plan.device
    assert tcq.calls[-3:] == [("wait", cuda1, ("main", "warm")), ("synchronize", cuda1, "warm"),
                              ("run", cuda1, "main")]
    assert tcq.plan.graph is None and not enc._tcq_maps()[0]


def test_a_tcq_plan_that_cannot_be_ordered_or_drained_is_dropped_unrun(tcq, monkeypatch):
    """When neither the wait nor the drain works, the warm stream may still
    write the plan's buffers.  The call fails closed: the plan leaves the cache
    and nothing runs it again."""
    tcq.faults["wait", ("main", "warm")] = RuntimeError("join")
    tcq.faults["synchronize", "warm"] = drain = RuntimeError("drain")
    with pytest.raises(RuntimeError, match="neither order") as raised:
        graph_call(monkeypatch, tcq.plan)
    assert type(raised.value) is window_viterbi._CaptureUnsyncedError and raised.value.__cause__ is drain
    names = [name for name, _, _ in tcq.calls]
    assert names.count("run") == 1 and "replay" not in names and "record" not in names and not enc._tcq_maps()[0]


def window_call(monkeypatch, plan):
    """``viterbi_window_fused`` with ``plan`` as the cached plan of the call's shape."""
    plans = window_viterbi._window_maps()[0]
    plans["other shape"] = OTHER
    monkeypatch.setattr(window_viterbi, "_plan_for_call", lambda **kwargs: (plans.setdefault("shape", plan), True))
    monkeypatch.setattr(window_viterbi, "_select_cuda_kind", lambda *args: None)
    monkeypatch.setattr(window_viterbi._WindowPlan, "bind", lambda plan, *args, **kwargs: None)
    targets, vectors = torch.empty(4, 8, device="meta"), torch.empty(1 << 4, 1, device="meta")
    return window_viterbi.viterbi_window_fused(targets, vectors, 4, 1, chunk=8, want_sse=False)


#: A cached plan of another shape, which a failed capture must leave in the cache.
OTHER = types.SimpleNamespace(drain=lambda: None)


def failed_window_call(monkeypatch, window, match, tail=(), raises=RuntimeError):
    """The call raises ``match`` and ends its log with ``tail``.  The caller has
    its stream back, and only the failed plan has left the cache."""
    with pytest.raises(raises, match=match) as raised:
        window_call(monkeypatch, window.plan)
    cuda1 = window.plan.device
    assert window.calls[len(window.calls) - len(tail):] == [(name, cuda1, detail) for name, detail in tail]
    assert window.stream() == "main" and window.plan.graph is None
    assert list(window_viterbi._window_maps()[0].items()) == [("other shape", OTHER)]
    return raised.value


def test_a_failed_window_warm_up_still_orders_the_callers_stream(window, monkeypatch):
    """A later call on the caller's stream reuses memory the warm-up writes on
    ``warm``, so the caller's stream must wait for ``warm`` even when the
    warm-up raises.  The plan leaves the cache, so no later call finds it
    uncaptured."""
    window.faults["run", "warm"] = RuntimeError("warm-up")
    failed_window_call(monkeypatch, window, "warm-up", [("run", "warm"), ("wait", ("main", "warm"))])


@pytest.mark.parametrize("fault", ["capture_begin", "capture_end"])
def test_a_failed_window_capture_gives_the_caller_its_stream_back(window, monkeypatch, fault):
    """``torch.cuda.graph`` selects the caller's stream again only after
    ``capture_end`` returns.  When ``capture_begin`` or ``capture_end`` raises,
    ``warm`` stays current unless an outer context restores it, and every later
    call of the caller then runs on ``warm``."""
    window.faults[fault, None] = RuntimeError(fault)
    failed_window_call(monkeypatch, window, fault)


def test_a_window_capture_that_cannot_order_the_caller_drains_the_warm_stream(window, monkeypatch):
    window.faults["wait", ("main", "warm")] = RuntimeError("join")
    failed_window_call(monkeypatch, window, "join", [("wait", ("main", "warm")), ("synchronize", "warm")])


def test_a_window_plan_that_cannot_be_ordered_or_drained_is_dropped(window, monkeypatch):
    """When neither the wait nor the drain works, the warm stream may still
    write the plan's buffers.  They were recorded on ``warm`` before the
    warm-up, so dropping the plan does not free them under it."""
    window.faults["wait", ("main", "warm")] = RuntimeError("join")
    window.faults["synchronize", "warm"] = drain = RuntimeError("drain")
    error = failed_window_call(monkeypatch, window, "neither order")
    assert type(error) is window_viterbi._CaptureUnsyncedError and error.__cause__ is drain
    names = [name for name, _, _ in window.calls]
    assert names.index("record_stream") < names.index("run") and names.count("run") == 1


def test_an_interrupted_window_capture_drops_the_plan(window, monkeypatch):
    """An interrupt is not an ``Exception``, and it must still take the plan out
    of the cache before it propagates."""
    window.faults["run", "warm"] = KeyboardInterrupt("interrupt")
    failed_window_call(monkeypatch, window, "interrupt", [("run", "warm"), ("wait", ("main", "warm"))],
                       raises=KeyboardInterrupt)


def test_a_window_replay_records_each_plan_buffer_on_the_callers_stream(window, monkeypatch):
    """A persistent plan's buffers are allocated on the stream of the call that built it,
    and the caching allocator orders their reuse after that stream only. A later call
    replays the plan on its own stream, and a worker that exits drops its plans with no
    drain, so each CUDA buffer of the plan is recorded on the stream of every call."""
    plan = window.plan
    for name in ("tuples", "wrows", "table"):
        setattr(plan, name, Held(window.log))
    plan.graph, plan.cuda_kind = Graph(), "a1"
    plan.descs, plan.desc = [(c, c, 1) for c in range(8)], torch.zeros(8, 3, dtype=torch.int32)
    plan.states_buf = torch.empty(4, 8, dtype=torch.long, device="meta")
    plan.final_cost = torch.empty(8, device="meta")
    monkeypatch.setattr(torch.cuda, "Event", Event)
    side = torch.cuda.Stream()
    side.name = "side"
    with torch.cuda.stream(side):
        states, sse = window_call(monkeypatch, plan)
    assert states.shape == (4, 8) and sse is None
    assert [detail for name, _, detail in window.calls if name == "record_stream"] == ["side"] * 4


def test_an_interrupted_tcq_capture_drops_the_plan_unrun(tcq, monkeypatch):
    """An interrupt propagates: there is no eager fallback, and the plan leaves the cache."""
    tcq.faults["run", "warm"] = KeyboardInterrupt("interrupt")
    with pytest.raises(KeyboardInterrupt):
        graph_call(monkeypatch, tcq.plan)
    names = [name for name, _, _ in tcq.calls]
    assert names.count("run") == 1 and "record" not in names and tcq.stream() == "main" and not enc._tcq_maps()[0]


class Plane(Held):
    """A plan buffer named by its slot: it logs each stream it is recorded on,
    and each copy a call returns of it."""

    def __init__(self, log, name):
        super().__init__(log)
        self.name = name

    def record_stream(self, stream):
        self.log("record_stream", (stream.name, self.name))

    def clone(self):
        self.log("clone", self.name)
        return self


def with_planes(tcq, monkeypatch):
    """``tcq``'s plan with a ``Plane`` in every slot but its device, graph and
    fence, and an ``sse`` that logs its read.

    Returns the log of one call on a stream: each buffer recorded on it, the
    bind, the replay, the two output copies, the ``sse`` read, and the fence
    after them."""
    plan = tcq.plan
    buffers = [name for name in type(plan).__slots__ if name not in ("device", "graph", "done")]
    for name in buffers:
        setattr(plan, name, Plane(tcq.log, name))
    monkeypatch.setattr(enc._TCQPlan, "finish_cost",
                        lambda plan, bits, want_sse, flag: (tcq.log("sse") or 0.0) if want_sse else None)
    return lambda stream, run, want_sse=False: [
        *[("record_stream", (stream, name)) for name in buffers], ("bind", stream), (run, stream),
        ("clone", "anchors"), ("clone", "bits"), *[("sse", None)] * want_sse, ("record", stream)]


@pytest.mark.parametrize("want_sse", [False, True])
def test_a_tcq_cache_hit_on_another_stream_waits_for_the_last_call(tcq, monkeypatch, want_sse):
    """A cached plan replayed on stream ``side`` after stream ``main`` must not
    bind over ``anchors`` while ``main`` still copies them out or reads the
    ``sse``.  ``side`` waits on the fence ``main`` recorded after its reads,
    before it binds; each call records its own fence after its own reads; a
    cache clear drains the last."""
    call = with_planes(tcq, monkeypatch)
    tcq.plan.graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.name = "side"
    tcq.calls.clear()
    graph_call(monkeypatch, tcq.plan, want_sse)
    with torch.cuda.stream(side):
        graph_call(monkeypatch, tcq.plan, want_sse)
    enc.tcq_plan_cache_clear()
    log = [(name, detail) for name, _, detail in tcq.calls if name not in ("current_stream", "stream")]
    assert log == [*call("main", "replay", want_sse), ("wait_event", "side"), *call("side", "replay", want_sse),
                   ("synchronize", "done")]
    assert {now for name, now, _ in tcq.calls if name != "stream"} == {tcq.plan.device}, tcq.calls


def test_a_tcq_plan_whose_capture_fails_is_recorded_on_the_callers_stream(tcq, monkeypatch):
    """The plan of a failed capture leaves the cache and runs once, eagerly, on
    the caller's stream; then nothing holds it.  The allocator would hand its
    buffers out after the stream that allocated them, so each buffer is
    recorded on the caller's stream, as the capture records each on its warm
    stream.  No cache hit can find the plan, so it records no fence."""
    call = with_planes(tcq, monkeypatch)
    tcq.faults["capture_begin", None] = RuntimeError("capture_begin")
    side = torch.cuda.Stream()
    side.name = "side"
    tcq.calls.clear()
    with torch.cuda.stream(side):
        graph_call(monkeypatch, tcq.plan)
    log = [(name, detail) for name, _, detail in tcq.calls]
    on_side = [entry for entry in call("side", "run") if entry[0] == "record_stream"]
    on_warm = [("record_stream", ("warm", name)) for _, (_, name) in on_side]
    assert [entry for entry in log if entry[0] == "record_stream"] == on_side + on_warm
    assert log[-3:] == call("side", "run")[-4:-1] and ("record", "side") not in log
    assert tcq.plan.graph is None and not enc._tcq_maps()[0]


@pytest.mark.parametrize("raised", [None, RuntimeError("replay"), KeyboardInterrupt("replay")])
def test_a_tcq_plan_whose_fence_fails_leaves_the_cache(tcq, monkeypatch, raised):
    """A call that cannot record its fence leaves a plan no later call can wait
    on, so the plan leaves the cache.  The fence error is raised only when the
    call raised nothing else: it never replaces the call's error or interrupt."""
    with_planes(tcq, monkeypatch)
    tcq.plan.graph = torch.cuda.CUDAGraph()
    tcq.faults["record", "main"] = fence = RuntimeError("fence")
    if raised is not None:
        tcq.faults["replay", "main"] = raised
    with pytest.raises(type(raised or fence)) as caught:
        graph_call(monkeypatch, tcq.plan)
    assert caught.value is (raised or fence) and not enc._tcq_maps()[0]


@pytest.fixture
def lru(monkeypatch):
    """The real plan cache over bare plans.  ``drain`` logs each plan it drains,
    and raises for each plan in ``failing``."""
    enc.tcq_plan_cache_clear()
    plan_class, drained, failing = enc._TCQPlan, [], []

    def drain(plan):
        drained.append(plan)
        if plan in failing:
            raise RuntimeError("drain")

    monkeypatch.setattr(plan_class, "drain", drain)
    monkeypatch.setattr(enc, "_TCQPlan", lambda **kwargs: object.__new__(plan_class))
    yield types.SimpleNamespace(drained=drained, failing=failing, build=lambda key: enc._tcq_plan(
        key, device=None, rows=0, cols=0, dtype=None, weight_dtype=None, forest=None, code=None,
        completion=0, span=1))
    failing.clear()
    enc.tcq_plan_cache_clear()


def test_evicted_and_cleared_tcq_plans_are_drained(lru):
    """A plan leaves the cache by LRU eviction or by a cache clear.  Either way
    a stream may still read its buffers, so each leaving plan is drained."""
    built = [lru.build(key) for key in range(enc._TCQ_PLAN_CACHE + 1)]
    assert lru.drained == built[:1]
    enc.tcq_plan_cache_clear()
    assert lru.drained == built and not enc._tcq_maps()[0]


def test_an_eviction_whose_drain_fails_caches_no_new_plan(lru):
    """An eviction drains before it allocates, so a drain that raises leaves no
    new, unfenced plan in the cache."""
    built = [lru.build(key) for key in range(enc._TCQ_PLAN_CACHE)]
    lru.failing.append(built[0])
    with pytest.raises(RuntimeError, match="drain"):
        lru.build("new")
    assert lru.drained == built[:1] and list(enc._tcq_maps()[0].values()) == built[1:]


def test_a_cache_clear_drains_every_plan_after_a_drain_fails(lru):
    """A cache clear drains every plan even after one drain raises, and then
    raises the first error."""
    built = [lru.build(key) for key in range(enc._TCQ_PLAN_CACHE)]
    lru.failing.append(built[0])
    with pytest.raises(RuntimeError, match="drain"):
        enc.tcq_plan_cache_clear()
    assert lru.drained == built and not enc._tcq_maps()[0]
