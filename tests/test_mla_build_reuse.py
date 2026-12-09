"""Retained native build identity must be checked before compiler or dlopen."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip('torch')
from tessera.errors import GrammarError
from tessera.serving import mla_prefill as mla


@pytest.fixture
def native_build(tmp_path, monkeypatch):
    source = tmp_path / 'kernel.cu'
    source.write_bytes(b'closed test kernel')
    nvcc = tmp_path / 'nvcc'
    nvcc.write_bytes(b'test compiler')
    include = tmp_path / 'include'
    header = include / 'flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh'
    header.parent.mkdir(parents=True)
    header.write_bytes(b'test header')
    env = ModuleType('flashinfer.jit.env')
    env.FLASHINFER_INCLUDE_DIR = include
    env.CCCL_INCLUDE_DIRS = []
    for name in ('flashinfer', 'flashinfer.jit'):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, 'flashinfer.jit.env', env)
    monkeypatch.setattr(mla.ext, 'native_source_path', lambda _: str(source))
    monkeypatch.setattr(mla.ext, 'toolchain_report', lambda _: {'nvcc':str(nvcc), 'complete':True})
    monkeypatch.setattr(mla.ext, '_nvcc_for_build', lambda: str(nvcc))
    monkeypatch.setattr(mla.ext, '_resolve_ninja', lambda: 'ninja')
    monkeypatch.setattr(mla.subprocess, 'check_output', lambda *a, **kw: 'Cuda compilation tools V13.0.88')
    monkeypatch.setattr(mla.torch.cuda, 'get_device_capability', lambda: (12, 1))
    monkeypatch.delenv('TESSERA_CENSUS_RUNTIME_IMAGE', raising=False)
    calls = []

    def compile_library(**kw):
        calls.append('compile')
        root = Path(kw['build_directory'])
        root.mkdir(parents=True, exist_ok=True)
        path = root / (kw['name'] + '.so')
        path.write_bytes(b'fake linked DSO')
        (root / 'build.ninja').write_text('fake selected build recipe '+kw['name'])
        return str(path)

    def native_library(path):
        calls.append('dlopen')

        def identity(pointer):
            values = dict(abi=1,cudacc_major=13,cudacc_minor=0,cudacc_build=88,
                          declared_fast_math=1,block_threads=384,heads=32,
                          tile_entries=64,model=3,groups=2)
            for name, value in values.items():
                setattr(pointer._obj, name, value)
            return 0

        return SimpleNamespace(tessera_mla_prefill_identity=identity,
                               tessera_mla_prefill_launch=lambda *args: 0)

    monkeypatch.setattr(mla, 'load', compile_library)
    monkeypatch.setattr(mla.ctypes, 'CDLL', native_library)
    return SimpleNamespace(root=tmp_path/'build', calls=calls, source=source,
                           header=header, nvcc=nvcc)


def test_repeat_runtime_load_reuses_retained_dso_without_compiler(native_build):
    first = mla.MlaPrefillLibrary(native_build.root)
    second = mla.MlaPrefillLibrary(native_build.root)
    assert first.path == second.path
    assert native_build.calls == ['compile', 'dlopen', 'dlopen']


def test_default_build_directory_carries_torch_version_and_python(native_build, monkeypatch):
    import torch
    from torch.utils import cpp_extension

    seen = []
    monkeypatch.setattr(cpp_extension, '_get_build_directory',
                        lambda name, verbose: seen.append(name) or str(native_build.root))
    mla.MlaPrefillLibrary(None)
    name, = seen
    for fragment in (torch.__version__.split('+')[0], f'py{sys.version_info[0]}{sys.version_info[1]}'):
        assert fragment in name, f'{name!r} omits {fragment!r} (tessera#2590)'


def test_tampered_retained_dso_refuses_before_native_load(native_build):
    first = mla.MlaPrefillLibrary(native_build.root)
    Path(first.path).write_bytes(b'FAKE LINKED DSO')
    native_build.calls.clear()
    with pytest.raises(RuntimeError, match='retained MLA'):
        mla.MlaPrefillLibrary(native_build.root)
    assert native_build.calls == []


@pytest.mark.parametrize('changed', ['header', 'nvcc', 'image'])
def test_changed_build_inputs_refused_before_loader(native_build, monkeypatch, changed):
    mla.MlaPrefillLibrary(native_build.root)
    if changed == 'image':
        monkeypatch.setenv('TESSERA_CENSUS_RUNTIME_IMAGE', 'different declared image')
    else:
        getattr(native_build, changed).write_bytes(b'different input bytes')
    native_build.calls.clear()
    with pytest.raises(RuntimeError, match='input drift'):
        mla.MlaPrefillLibrary(native_build.root)
    assert native_build.calls == []


def test_missing_retained_selection_never_compiles(native_build):
    with pytest.raises(RuntimeError, match='missing retained'):
        mla.MlaPrefillLibrary(native_build.root, require_retained=True)
    assert native_build.calls == []


def test_default_cannot_adopt_experimental_build(native_build):
    mla.MlaPrefillLibrary(native_build.root, p0_buffers=True)
    native_build.calls.clear()
    with pytest.raises(RuntimeError, match='missing retained'):
        mla.MlaPrefillLibrary(native_build.root, require_retained=True)
    assert native_build.calls == []


def test_selections_in_one_directory_retain_their_own_recipe(native_build):
    baseline = mla.MlaPrefillLibrary(native_build.root)
    candidate = mla.MlaPrefillLibrary(native_build.root, p0_buffers=True)
    reused = mla.MlaPrefillLibrary(native_build.root, require_retained=True)
    assert reused.path == baseline.path != candidate.path
    assert native_build.calls == ['compile','dlopen','compile','dlopen','dlopen']


def test_bound_retained_manifest_refuses_changed_evidence(native_build):
    import hashlib
    built = mla.MlaPrefillLibrary(native_build.root)
    path = built.build.manifest_path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    mla.MlaPrefillLibrary(native_build.root, require_retained=True,
                         retained_manifest_sha256=digest)
    path.write_text(path.read_text()+' ')
    native_build.calls.clear()
    with pytest.raises(RuntimeError, match='manifest SHA-256 mismatch'):
        mla.MlaPrefillLibrary(native_build.root, require_retained=True,
                             retained_manifest_sha256=digest)
    assert native_build.calls == []


@pytest.mark.parametrize('selector', ['mutation', 'p0_buffers', 'p0_wrong_pass'])
@pytest.mark.parametrize('value', ['0', 1])
def test_non_boolean_build_selectors_refused(native_build, selector, value):
    with pytest.raises(ValueError, match='exact booleans'):
        mla.MlaPrefillBuild(native_build.root, **{selector:value})
    assert native_build.calls == []


@pytest.mark.parametrize('selectors', [dict(p0_wrong_pass=True), dict(mutation=True,p0_buffers=True)])
def test_ambiguous_mutation_selection_refused(native_build, selectors):
    with pytest.raises(ValueError):
        mla.MlaPrefillBuild(native_build.root, **selectors)
    assert native_build.calls == []


def test_concurrent_cold_selections_share_only_their_own_recipe(native_build, monkeypatch):
    selections = [False, False, True]
    cold = threading.Barrier(len(selections))
    worker = threading.local()
    exists = Path.exists

    def observe(path):
        present = exists(path)
        if path.name.endswith('.manifest.json') and not present and not getattr(worker, 'cold', False):
            worker.cold = True
            cold.wait(timeout=30)
        return present

    monkeypatch.setattr(Path, 'exists', observe)
    with ThreadPoolExecutor(len(selections)) as pool:
        builds = list(pool.map(lambda p0: mla.MlaPrefillBuild(native_build.root, p0_buffers=p0), selections))
    assert native_build.calls == ['compile', 'compile']
    assert builds[0].manifest == builds[1].manifest != builds[2].manifest
    for build in builds:
        assert build._read_retained() == build.manifest
        assert (native_build.root / f'{build.name}.ninja').read_text().endswith(build.name)


def test_interrupted_manifest_publication_can_retry(native_build, monkeypatch):
    def interrupt(*args, **kwargs):
        raise OSError('injected publication failure')

    with monkeypatch.context() as patch:
        patch.setattr(mla.json, 'dumps', interrupt)
        with pytest.raises(OSError, match='publication failure'):
            mla.MlaPrefillBuild(native_build.root)
    assert not list(native_build.root.glob('*.manifest.json'))
    build = mla.MlaPrefillBuild(native_build.root)
    assert build._read_retained() == build.manifest


def test_stale_build_ninja_from_another_selector_is_refused(native_build, monkeypatch):
    def stale_compile(**kw):
        root = Path(kw['build_directory'])
        root.mkdir(parents=True, exist_ok=True)
        path = root / (kw['name'] + '.so')
        path.write_bytes(b'fake linked DSO')
        (root / 'build.ninja').write_text('fake selected build recipe tessera_mla_prefill_otherselector00')
        return str(path)

    monkeypatch.setattr(mla, 'load', stale_compile)
    with pytest.raises(RuntimeError, match='build.ninja does not describe'):
        mla.MlaPrefillBuild(native_build.root)
    assert not list(native_build.root.glob('*.manifest.json'))


def _launch_tensors(device, *, physical_device="cpu"):
    torch = mla.torch

    class DeviceTensor(torch.Tensor):
        @property
        def device(self):
            return device

    def empty(shape, dtype):
        t = torch.empty(shape, dtype=dtype, device=physical_device)
        return t if t.device == device else t.as_subclass(DeviceTensor)

    return [empty((2, 32, 512), torch.bfloat16), empty((1, 64, 656), torch.uint8),
            empty((2, 2176), torch.int32), empty((2, 32, 512), torch.bfloat16),
            empty((2, 40), torch.float32)[:, :32]]


def test_retained_launch_configures_on_query_device(native_build, monkeypatch):
    from contextlib import contextmanager

    current = mla.torch.device('cuda:0')
    query_device = mla.torch.device('cuda:1')

    @contextmanager
    def device(selected):
        nonlocal current
        previous, current = current, selected
        try:
            yield
        finally:
            current = previous

    monkeypatch.setattr(mla.torch.cuda, 'device', device)
    monkeypatch.setattr(mla.torch.cuda, 'current_stream', lambda dev: SimpleNamespace(cuda_stream=1))
    lib = mla.MlaPrefillLibrary(native_build.root)
    seen = []
    lib.launch = lambda *args: seen.append(current) or 0
    lib.call(1, *_launch_tensors(query_device))
    assert seen == [query_device]
    assert current == mla.torch.device('cuda:0')


def test_retained_handles_serialize_native_configuration(native_build, monkeypatch):
    device = mla.torch.device('cuda:0')
    monkeypatch.setattr(mla.torch.cuda, 'device', lambda dev: nullcontext())
    monkeypatch.setattr(mla.torch.cuda, 'current_stream', lambda dev: SimpleNamespace(cuda_stream=1))
    active = threading.Event()
    contender = threading.Event()
    mutex = threading.Lock()

    class Slot:
        def __enter__(self):
            if not mutex.acquire(blocking=False):
                contender.set()
                mutex.acquire()

        def __exit__(self, *exc):
            mutex.release()

    monkeypatch.setattr(mla.MlaPrefillLibrary, '_launch_locks', {(device, 1): Slot()}, raising=False)
    first, second = (mla.MlaPrefillLibrary(native_build.root) for _ in range(2))

    def initialize(*args):
        active.set()
        assert contender.wait(30)
        active.clear()
        return 0

    def reuse(*args):
        overlap = active.is_set()
        contender.set()
        assert not overlap, 'two handles entered native configuration together'
        return 0

    first.launch, second.launch = initialize, reuse
    tensors = _launch_tensors(device)
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(first.call, 1, *tensors)
        assert active.wait(30)
        two = pool.submit(second.call, 1, *tensors)
        one.result()
        two.result()


@pytest.fixture
def recorded_launch(monkeypatch):
    torch = mla.torch
    real_cuda = torch.cuda.is_available()
    tensors = _launch_tensors(torch.device("cuda", 0), physical_device="cuda" if real_cuda else "cpu")
    args = dict(zip(("q", "kv", "indices", "out", "lse"), tensors))
    if not real_cuda:
        monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=1))
    calls = []
    lib = object.__new__(mla.MlaPrefillLibrary)
    lib.launch = lambda *pointers: calls.append(pointers) or 0
    lib.call(1, **args)
    assert len(calls) == 1
    assert calls[0][1:6] == tuple(t.data_ptr() for t in tensors)
    assert calls[0][-4:-1] == (64 * 656, 40, 656)
    return lib, args, calls


@pytest.mark.parametrize("field", ["q", "kv", "indices", "out", "lse"])
def test_library_refuses_negative_view_before_launch(field, recorded_launch):
    lib, args, calls = recorded_launch
    args[field] = args[field]._neg_view()
    with pytest.raises(GrammarError, match=rf"^{field} .*negative view"):
        lib.call(1, **args)
    assert len(calls) == 1


@pytest.mark.parametrize("field,change,reason", [
    ("q", lambda t: t[:1].expand_as(t), "contiguous"),
    ("kv", lambda t: t[:, :1].expand_as(t), "contiguous"),
    ("indices", lambda t: t[:, :1].expand_as(t), "contiguous"),
    ("out", lambda t: t[:, :, :511], "shape"),
    ("out", lambda t: t.view(mla.torch.float16), "bfloat16"),
    ("out", lambda t: t.new_empty(t.numel() + 1)[1:].view_as(t), "16-byte aligned"),
    ("lse", lambda t: t[:, :1].expand_as(t), "adjacent heads"),
    ("lse", lambda t: t.as_strided(t.shape, (31, 1)), "row pitch"),
], ids=["query-stride", "cache-stride", "index-stride", "output-shape", "output-dtype",
        "output-alignment", "lse-inner-stride", "lse-row-pitch"])
def test_mla_refuses_invalid_layout(field, change, reason, recorded_launch):
    lib, args, calls = recorded_launch
    args[field] = change(args[field])
    with pytest.raises(GrammarError, match=rf"^{field} .*{reason}"):
        lib.call(1, **args)
    assert len(calls) == 1


@pytest.mark.parametrize("case,reason", [
    ("output-input", "out overlaps q"),
    ("output-output", "lse overlaps out"),
    ("expanded-output", "out .*contiguous"),
])
def test_mla_refuses_aliased_outputs(case, reason, recorded_launch):
    lib, args, calls = recorded_launch
    if case == "output-input":
        args["out"] = args["q"]
    else:
        backing = args["out"].flatten()
        args["lse"] = backing[8:136].view(mla.torch.float32).view(2, 32)
        if case == "expanded-output":
            args["out"] = backing[:1].expand_as(args["q"])
    with pytest.raises(GrammarError, match=reason):
        lib.call(1, **args)
    assert len(calls) == 1
