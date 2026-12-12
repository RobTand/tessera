"""Check the parity and byte counts that admit a Metal benchmark."""
from contextlib import nullcontext
import importlib
import re
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
from tessera import metal_reference as ref  # noqa: E402


@pytest.fixture
def bench(monkeypatch):
    """Run benchmark policy with NumPy arrays in place of Metal buffers."""
    import tools
    import tessera

    mx = NS(__version__="0.32.5", array=np.array, float16=np.float16, float32=np.float32, bfloat16="bf16",
            random=NS(key=int, normal=lambda shape, key: np.ones(shape)))
    with patch.dict(sys.modules, {"mlx": NS(core=mx), "mlx.core": mx}), \
            patch.dict(vars(tools)), patch.dict(vars(tessera)), patch.object(sys, "path", sys.path.copy()):
        from tools import metal_bench as bench
        monkeypatch.setattr(bench, "RUNGS", {"TESSERA_BF16_K1": 1024})
        yield bench


def _import_kernels(**mlx):
    """``tessera.metal_kernels``, imported fresh over an ``mlx.core`` that holds only ``mlx`` and the dtypes."""
    import tessera

    mx = NS(float16="f16", bfloat16="bf16", float32="f32", **mlx)
    with patch.dict(sys.modules, {"mlx": NS(core=mx), "mlx.core": mx}), patch.dict(vars(tessera)):
        sys.modules.pop("tessera.metal_kernels", None)
        return importlib.import_module("tessera.metal_kernels")


@pytest.mark.parametrize("version", ["0.32.0", "0.32.0.post1", "0.32.0+abc1234", "0.32.5", "0.32.5.dev1",
                                     "0.33.0.dev20270101+abc1234", "0.33.0rc1", "1.0.0"])
def test_an_mlx_at_or_above_the_floor_imports_the_kernels(version):
    assert _import_kernels(__version__=version).ACT


@pytest.mark.parametrize("version", [
    "0.31.2", "0.31.0", "0.30.9", "0.32.0.dev20260601+abc1234", "0.32.0rc1", "0.32", "", "nightly", None, 32, ...,
    "0.32.0+", "0.32.0.postjunk", "0.32.5garbage"],
    ids=lambda v: {"": "empty", ...: "absent"}.get(v, str(v)))
def test_an_mlx_below_the_floor_or_with_no_readable_version_is_refused_by_name(version):
    """MLX 0.31.2 and older name a kernel by ``name`` alone, and ``version.h`` said 0.32.0 before that changed."""
    mlx = {} if version is ... else {"__version__": version}
    found = re.escape(repr(mlx.get("__version__")))
    with pytest.raises(RuntimeError, match=rf"mlx >= 0\.32\.0, but mlx\.core\.__version__ is {found}:"):
        _import_kernels(**mlx)


def test_moe_parity_rejects_nan_before_max(bench, monkeypatch):
    stack = NS(projections=[NS(experts=[NS(rows=2)])] * 3)
    monkeypatch.setattr(ref, "gather_metal_rows", lambda *_: np.eye(2))
    def bad():
        return np.array([[[np.nan, 100.]]], np.float16)

    monkeypatch.setattr(bench.mo, "metal_routed_swiglu", lambda *_: bad())
    with pytest.raises(SystemExit, match="parity"):
        bench.moe_parity(stack, None, bad, np.ones((1, 2)), np.array([[0]]))


def test_prefill_checks_forced_fp16_arm_before_timing(bench, monkeypatch):
    p = NS(rows=2, cols=2, words=np.zeros(4, np.int32), row_scale=np.ones(2))
    monkeypatch.setattr(bench, "DENSE", {"in_proj_qkv": (2, 2)})
    monkeypatch.setattr(bench, "dense_copies", lambda *_: ([p], None, [p]))
    monkeypatch.setattr(ref, "gather_metal_rows", lambda *_: np.eye(2))
    monkeypatch.setattr(bench.mo, "metal_dense", lambda a, x, dtype: x.astype(dtype))
    monkeypatch.setattr(bench.mo, "metal_dense_gemv", bench.mo.metal_dense)
    monkeypatch.setattr(bench.mo, "metal_dense_prefill", lambda a, x, dtype: np.zeros_like(x, dtype=dtype))
    monkeypatch.setattr(bench, "gpu_block", lambda *_: pytest.fail("timed a corrupt P1 arm"))
    with pytest.raises(SystemExit, match="parity"):
        bench.bench_prefill({})


def test_stream_reads_disjoint_word_ranges_across_layers(bench, monkeypatch):
    words = np.arange(48, dtype=np.uint32)
    parts = [NS(words=np.pad(w, (0, bench.mk.PAD_WORDS))) for w in np.split(words, 6)]
    layers = [NS(gate=g, up=u, down=d) for g, u, d in (parts[:3], parts[3:])]
    seen = []
    monkeypatch.setattr(bench.mx, "sum", lambda a: seen.extend(a.tolist()), raising=False)

    monkeypatch.setattr(bench, "MOE", {"test": dict(experts=2, k=1, hidden=1)})
    monkeypatch.setattr(bench, "CYCLE_BYTES", words.nbytes)
    monkeypatch.setattr(bench, "moe_layers", lambda *_: ([(None, None)], layers))
    monkeypatch.setattr(bench, "stock_moe", lambda *_: [[], []])
    monkeypatch.setattr(bench, "live_bytes", lambda *_: 5 * words.itemsize)
    monkeypatch.setattr(bench, "moe_parity", lambda *_: None)
    monkeypatch.setattr(bench.mo, "routed_plan", lambda *_: NS(path="test", gate_up=None, tm=1, tn=1))
    monkeypatch.setattr(bench, "moe_grids", lambda *_: [])
    monkeypatch.setattr(bench, "gpu_block", lambda *_: nullcontext())
    monkeypatch.setattr(bench, "gpu_power", lambda *_: {})
    monkeypatch.setattr(bench, "add", lambda *args, **kw: None)

    def capture(arms):
        calls, size = arms["stream"]
        seen.clear()
        for call in calls:
            call()
        assert seen == words.tolist()
        assert size * len(calls) == words.nbytes
        return {"tessera": {}}

    monkeypatch.setattr(bench, "time_arms", capture)
    bench.bench_moe({})
