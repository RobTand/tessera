"""Shared fixtures for serving moe dispatch tests."""
from __future__ import annotations
from vllm_stub_support import runtime_fixture

import sys
import types
import pytest
torch = pytest.importorskip("torch")


def _module(name):
    value = types.ModuleType(name)
    sys.modules[name] = value
    return value


def _moe_class(module, name, base=torch.nn.Module):
    cls = type(name, (base,), {})
    cls.__module__ = module.__name__
    return cls


def _install_vllm_stubs():
    _module("vllm")
    # Ordinary MoE dispatch has no current model-construction context.
    setattr(_module("vllm.config"), "get_current_vllm_config_or_none", lambda: None)
    _module("vllm.model_executor")
    _module("vllm.model_executor.layers")
    _module("vllm.model_executor.layers.quantization")
    linear = _module("vllm.model_executor.layers.linear")
    class LinearBase:
        def __init__(self, input_size=0, output_size=0, quant_config=None, prefix=""):
            self.input_size = input_size
            self.output_size = output_size
            self.quant_config = quant_config
            self.prefix = prefix
    linear.LinearBase = LinearBase
    linear.UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})
    linear.LinearMethodBase = type("LinearMethodBase", (), {})
    linear.register_weight_loader_v2_supported_method = lambda cls: cls
    parameter = _module("vllm.model_executor.parameter")

    class StubParameter(torch.nn.Parameter):
        def __new__(cls, data, **kwargs):
            return super().__new__(cls, data, requires_grad=False)

        def __init__(self, data, **kwargs):
            pass
    parameter.ModelWeightParameter = StubParameter
    parameter.BasevLLMParameter = StubParameter
    parameter.ChannelQuantScaleParameter = StubParameter
    parameter.PerTensorScaleParameter = StubParameter
    base = _module("vllm.model_executor.layers.quantization.base_config")
    base.QuantizationConfig = type("QuantizationConfig", (), {})
    base.QuantizeMethodBase = object
    embedding = _module("vllm.model_executor.layers.vocab_parallel_embedding")
    embedding.UnquantizedEmbeddingMethod = type("UEM", (), {})
    embedding.VocabParallelEmbedding = type("VPE", (), {})
    embedding.ParallelLMHead = type(
        "ParallelLMHead", (embedding.VocabParallelEmbedding,), {})
    fused = _module("vllm.model_executor.layers.fused_moe")
    fused.RoutedExperts = _moe_class(fused, "RoutedExperts")
    # The rename the hand-maintained roster never learned: a second layer
    # class the MoE module defines, which the old frozenset did not contain.
    fused.FutureMoE = _moe_class(fused, "FutureMoE")
    # Not a layer: the scan must not treat every type in the module as one.
    fused.FusedMoEConfig = _moe_class(fused, "FusedMoEConfig", base=object)
    distributed = _module("vllm.distributed")
    distributed.get_tensor_model_parallel_world_size = lambda: 1


runtime_modules = runtime_fixture(lambda: _install_vllm_stubs())
