"""GLM-5-Next model detection and the source pins shared by its overrides."""
from __future__ import annotations

from typing import Any, Callable
import weakref

from .stock_interface import InspectedInterface as _Interface

GLM5NEXT_ARCHITECTURES = frozenset({"Glm5NextForConditionalGeneration", "Glm5NextForCausalLM"})

#: The modules the SP rebind reads or depends on, in ``_Interface.digests`` order.
SP_MODULES = (
    "vllm.models.glm5next.common.model",
    "vllm.model_executor.layers.fused_moe.runner.moe_runner",
    "vllm.model_executor.layers.linear",
    "vllm.models.common.ops.sequence_parallel",
    "vllm.distributed.communication_op",
    # Exact SP: the split rule and the dispatch that reads it at call time.
    "vllm.model_executor.kernels.mhc.tilelang_kernels",
    "vllm.model_executor.kernels.mhc.tilelang",
    "vllm.model_executor.layers.mhc",
    "vllm.utils.deep_gemm",
    # SP's selected collective must have an active writer, not merely an object.
    "vllm.distributed.device_communicators.cuda_communicator",
    "vllm.distributed.device_communicators.all_reduce_utils",
    "vllm.distributed.device_communicators.pynccl",
    "vllm.distributed.parallel_state",
    "vllm.utils.torch_utils",
    # Writer flags cannot transition during a model RPC on this qualified lifecycle.
    "vllm.v1.worker.gpu_worker",
    "vllm.v1.engine.core",
    "vllm.v1.executor.multiproc_executor",
)

#: sha256 of each module in SP_MODULES order, read inside
#: localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a
#: (vLLM 0.30.1rc1.dev336+gaf5b4857e, nightly-20260929).
_INTERFACES = (
    _Interface("nightly-20260929", (
        "9ad4952e048bdec4991327e2877fae8d1385743a371bf69a2de90610d4d3b68e",
        "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5",
        "7a9b90937865fa35d955ffc2017f23d3997bc4fba954e2667870b1b4854a38e0",
        "699fde98360fc8d604055e2987d93108ee489e87cc5563949d2a3dcd838eb8bd",
        "3c3f8ac60db38ece891d39dc1e2f6f1947ad438685893d2e5777d072320bd1b8",
        "61a384a091344d8207a04b2b7c74d30a81626eec4c068cf1dd034699cbfc34b5",
        "204e19209db5b19eb3dd25ea6ae10c84425dee02ef5bc896eca3f83da6149a8e",
        "433d750a4d669ad468679b1faf0a3f1e846410198fb4a1eeee2d14cfe55e6a55",
        "3c6652c4fcf2a6aa2e8c95d52056c2d86355a057d1234715b2d4b14c052dfc61",
        "2a0695d8b46757be83b38fe657df605ba0bfb2ef2dfa690c78c57419bbad0762",
        "b41e3ab17e21d81c7516cbef29850b0096ad3efd73d23538300af652ffce42d6",
        "4c51becc2ebfd41910526b93d7bd8e9e36312df444fdfb55fa2fbc92b0f8f88e",
        "a33fc846e0f4e682a644ce712d862806ecfa12dca6e5f641806e2e7991cd0087",
        "eab9ea0a3d3b9792fd7e3076cca1a3484031b22ce662baa7709cb5a68dc2115f",
        "d473435a9bfa30d5dc47f46245fe89d9be7cb4bcc74649e064180cb4dc30346d",
        "f116962c35d9d312b20b0b76c34a8cdaa6d3f1d31f2036db4e123957d2d1555b",
        "11a1554380d1efa516bb481416c798798d5839f38ac3b0f379ef4b8b547f4d1b",
    )),
)


def is_glm5next(config: Any) -> bool:
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    archs = set(getattr(hf, "architectures", None) or ())
    return bool(archs & GLM5NEXT_ARCHITECTURES)


def cached_install(cache: dict, key: Any, config: Any, install: Callable[..., bool], *args: Any) -> bool:
    """Reuse the install decision while the same config owns this key."""
    entry = cache.get(key)
    if entry is not None and entry[0]() is config:
        return entry[1]

    def discard(ref):
        current = cache.get(key)
        if current is not None and current[0] is ref:
            del cache[key]

    try:
        owner = weakref.ref(config, discard)
    except TypeError:
        # Some configs cannot take a weak reference. Hold them until the cache clears.
        owner = lambda: config
    active = install(config, *args)
    cache[key] = owner, active
    return active
