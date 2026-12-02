"""Shared fixtures for serving dispatch tests."""
from __future__ import annotations
from vllm_stub_support import runtime_fixture

import sys
import types
import pytest
torch = pytest.importorskip("torch")
from tessera.serving.scheme import TESSERA_FP8, TESSERA_MODE_ENV as TESSERA_MODE_ENV, TESSERA_NVFP4


def _install_vllm_stubs():
    def module(name):
        value = types.ModuleType(name)
        sys.modules[name] = value
        return value
    module("vllm")
    current = module("vllm.config")
    current.get_current_vllm_config_or_none = lambda: None
    module("vllm.model_executor")
    module("vllm.model_executor.layers")
    module("vllm.model_executor.layers.quantization")
    linear = module("vllm.model_executor.layers.linear")
    linear.LinearBase = type("LinearBase", (), {})
    linear.UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})
    linear.LinearMethodBase = type("LinearMethodBase", (), {})
    linear.register_weight_loader_v2_supported_method = lambda cls: cls
    parameter = module("vllm.model_executor.parameter")

    class StubParameter(torch.nn.Parameter):
        def __new__(cls, data, **kwargs):
            return super().__new__(cls, data, requires_grad=False)

        def __init__(self, data, **kwargs):
            pass
    parameter.ModelWeightParameter = StubParameter
    parameter.BasevLLMParameter = StubParameter
    parameter.ChannelQuantScaleParameter = StubParameter
    parameter.PerTensorScaleParameter = StubParameter
    base = module("vllm.model_executor.layers.quantization.base_config")
    base.QuantizationConfig = type("QuantizationConfig", (), {})
    base.QuantizeMethodBase = object
    embedding = module("vllm.model_executor.layers.vocab_parallel_embedding")
    embedding.UnquantizedEmbeddingMethod = type("UEM", (), {})
    embedding.VocabParallelEmbedding = type("VPE", (), {})
    embedding.ParallelLMHead = type("ParallelLMHead", (embedding.VocabParallelEmbedding,), {})
    fused = module("vllm.model_executor.layers.fused_moe")
    fused.RoutedExperts = type("RoutedExperts", (), {})
    # A world size of ONE by default: without this module
    # ``_require_a_cutter``'s import fails, the broad ``except`` swallows it,
    # and the TP gate would be untested rather than passing.
    distributed = module("vllm.distributed")
    distributed.get_tensor_model_parallel_world_size = lambda: 1


runtime_modules = runtime_fixture(lambda: _install_vllm_stubs())


@pytest.fixture(autouse=True)
def _the_platform_these_tests_are_about(monkeypatch):
    """Dispatch is what this file tests; WHICH platform executes it is not.

    Since #457 a quantized route refuses on a platform the runtime contract
    publishes as executing none of its family, and the contract publishes
    exactly that for ``gfx1151`` and ``gfx1201``.  Run on a real AMD device --
    which this suite now is, on wsl-gpu -- every FP8 and NVFP4 dispatch here
    refused, correctly, and said nothing about dispatch.  So the platform is
    pinned to the one these cases describe.  The gate itself is exercised
    against both answers in ``test_serving_platform_gate.py``; pinning it here
    is the opposite of hiding it.

    ``probed_platform_token`` and not ``platform_token``: the build override
    must not be the thing a test reaches for, or a stray
    ``TESSERA_PLATFORM_TOKEN`` in an operator's shell would decide what the
    suite exercises.
    """
    from tessera.serving import backend, telemetry

    monkeypatch.setattr(backend, "probed_platform_token",
                        lambda device=0, torch=None: "sm_121")
    telemetry.reset_platform_for_tests()
    yield
    telemetry.reset_platform_for_tests()
TARGET = "model.layers.0.self_attn.qkv_proj"


def _scheme(**over):
    return {"family": TESSERA_NVFP4, "grid": "E2M1x2", "body": "WINDOW", "plane": "LUT", "q256": 896,
            "rows": 2048, "columns": 1024, "wire_bytes": 1048576,
            "roles": [["q_proj", 1024], ["k_proj", 512], ["v_proj", 512]], **over}


def _moe_scheme(experts=4, hidden=128, inter=64, family=TESSERA_FP8, grid="E4M3",
                body="WINDOW", plane="CHANNEL", q256=1024, **over):
    """A routed-MoE scheme at the shape ``validate_tessera_moe_scheme`` reads."""
    return {"family": family, "structure": "routed_moe", "grid": grid, "body": body,
            "plane": plane, "experts": experts,
            "expert_ids": list(range(experts)),
            "expert_classes": [{"start": 0, "end": experts,
                                "q256": {"w13": [q256, q256], "w2": [q256]}}],
            "groups": {
                "w13": {"rows": 2 * inter, "columns": hidden, "q256": q256,
                        "wire_stride": 4096,
                        "roles": [["gate_proj", inter], ["up_proj", inter]]},
                "w2": {"rows": hidden, "columns": inter, "q256": q256, "wire_stride": 4096,
                       "roles": [["down_proj", hidden]]}},
            **over}


#: What a current exporter stamps beside the groups: the container schema minor
#: these bytes were written at, and -- derived from it, never typed -- whether a
#: rank may cut its own shard out of them (``export._write_config``,
#: ``slicing.tp_agnostic_at_minor``, tessera#328).  Taken from the code that
#: writes it rather than restated, so a checkpoint whose declaration moves is a
#: failing test here and not a silently different fixture.
def _slicing_declaration():
    from tessera.container import SCHEMA_MINOR
    from tessera.slicing import tp_agnostic_at_minor

    return {"schema_minor": SCHEMA_MINOR,
            "tp_agnostic": tp_agnostic_at_minor(SCHEMA_MINOR)}
_UNSET = object()


def _config(scheme=None, targets=(TARGET,), ignore=(), extra_groups=None, quant_method="tessera",
            slicing=_UNSET):
    groups = {"tessera": {"format": "TESSERA", "targets": list(targets),
                          "scheme": _scheme() if scheme is None else scheme}}
    if extra_groups:
        groups.update(extra_groups)
    return {"quant_method": quant_method, "format": "tessera",
            **(_slicing_declaration() if slicing is _UNSET else slicing),
            "config_groups": groups, "ignore": list(ignore)}


def _layer():
    from vllm.model_executor.layers.linear import LinearBase
    return object.__new__(LinearBase)
