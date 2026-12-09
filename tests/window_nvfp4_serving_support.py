"""Shared checks for the two WINDOW serving methods."""
import hashlib
import importlib
import sys
import types

import torch

from tessera.serving.residency import resident_storage_bytes
from tessera.serving.telemetry import read_route
from tessera.serving.scheme import TESSERA_NVFP4

BATCHES = (1, 4, 5, 8, 9, 32, 64)


def residency(method, layer, price):
    tensors = [*layer.named_parameters(), *layer.named_buffers(), *method.resident_tensors(layer)]
    assert all(t.is_cuda for _, t in tensors if t.numel())
    actual = resident_storage_bytes(tensors)
    assert actual == price
    return actual


def weight_bytes(method, layer, activation_fields):
    return resident_storage_bytes((name, tensor) for name, tensor in method.resident_tensors(layer)
                                  if name.rsplit(".", 1)[-1] not in activation_fields)


def compare_forwards(layer, operator, pair, columns, run, reference):
    """Replay with new input at the captured address and check the actual BF16 bits."""
    digest = hashlib.sha256()
    for m in BATCHES:
        generator = torch.Generator().manual_seed(2229 + m)
        x = torch.randn(m, columns, generator=generator).bfloat16().cuda()
        expected = reference(x)
        got = run(x)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
        record = read_route(layer)
        assert record["contract"] == operator
        assert (record["symbol"], record["decoder"]) == pair
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run(x)
        x.copy_(torch.randn(m, columns, generator=generator).bfloat16())
        changed = reference(x)
        assert not torch.equal(changed, expected)
        graph.replay()
        assert torch.equal(output.view(torch.int16), changed.view(torch.int16))
        for value in (got, output):
            digest.update(value.view(torch.int16).cpu().numpy().tobytes())
    return digest.hexdigest()


def install_moe_protocol(monkeypatch):
    class Base:
        def __init__(self, moe):
            self.moe = moe

    def module(name, **attributes):
        mod = types.ModuleType(name)
        vars(mod).update(attributes)
        monkeypatch.setitem(sys.modules, name, mod)

    def set_weight_attrs(parameter, attrs):
        for key, value in attrs.items():
            setattr(parameter, key, value)

    prefix = "vllm.model_executor.layers.fused_moe."
    module(prefix + "fused_moe_method_base", FusedMoEMethodBase=Base)
    module(prefix + "config", FusedMoEQuantConfig=types.SimpleNamespace(make=lambda **facts: facts))
    # An installed vLLM keeps its own module: its parameter.py imports
    # copy_weight_ from it, which a whole stub hides (tessera#2709).
    name = "vllm.model_executor.utils"
    try:
        utils = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if not f"{name}.".startswith(f"{exc.name}."):
            raise  # vLLM is installed but cannot import: say so, do not stub over it
        module(name, set_weight_attrs=set_weight_attrs)
    else:
        monkeypatch.setattr(utils, "set_weight_attrs", set_weight_attrs)


def _scheme(rows=256, columns=1024, roles=None, **over):
    s = {"family": TESSERA_NVFP4, "grid": "E2M1x2", "body": "WINDOW", "plane": "LUT", "span": 1, "q256": 896,
         "rows": rows, "columns": columns, "wire_bytes": 4096,
         "roles": roles if roles is not None else [["weight", rows]]}
    s.update(over)
    return s


def _install_vllm_stubs(monkeypatch):
    class _LinearMethodBase:
        pass

    def _param(data, **_kw):
        return torch.nn.Parameter(data, requires_grad=False)

    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.LinearMethodBase = _LinearMethodBase
    parameter = types.ModuleType("vllm.model_executor.parameter")
    parameter.ModelWeightParameter = _param
    parameter.BasevLLMParameter = _param
    for name, mod in (("vllm", types.ModuleType("vllm")),
                      ("vllm.model_executor", types.ModuleType("vllm.model_executor")),
                      ("vllm.model_executor.layers", types.ModuleType("vllm.model_executor.layers")),
                      ("vllm.model_executor.layers.linear", linear),
                      ("vllm.model_executor.parameter", parameter)):
        monkeypatch.setitem(sys.modules, name, mod)


def _register_runtime_fp4_op():
    """Register the runtime's ``scaled_fp4_quant`` BEFORE the stubs go in.

    ``_install_vllm_stubs`` replaces ``sys.modules['vllm']`` with a bare module,
    so after it runs the real ``vllm._custom_ops`` cannot be imported and the
    operator the route executes never registers.  The suite only worked when an
    earlier test file had already registered it as a side effect (this file
    passes in the A4 group, where ``test_kernel_a4.py`` runs first, and fails
    when it is collected alone); the bootstrap cannot depend on test order.
    """
    if callable(getattr(torch.ops._C, "scaled_fp4_quant", None)):
        return
    try:
        import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)
    except Exception as exc:  # noqa: BLE001 -- one diagnosis for every cause
        raise RuntimeError(
            "this suite drives the route's own A side, the runtime's registered "
            f"scaled_fp4_quant, which could not be registered ({type(exc).__name__}: "
            f"{exc})") from exc
