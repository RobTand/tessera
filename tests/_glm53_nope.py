"""Load the real NoPE gate with CPU stand-ins for the vLLM import boundary."""
from enum import Enum
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

import tessera.serving as serving

Graph = Enum("CUDAGraphMode", "NONE PIECEWISE FULL FULL_DECODE_ONLY FULL_AND_PIECEWISE")
Mode = Enum("CompilationMode", "NONE STOCK_TORCH_COMPILE DYNAMO_TRACE_ONCE VLLM_COMPILE")


@pytest.fixture
def nope(monkeypatch):
    mla = "vllm.v1.attention.backends.mla."
    modules = {
        "vllm": NS(), "vllm.config": NS(get_current_vllm_config=None),
        "vllm.config.compilation": NS(CompilationMode=Mode, CUDAGraphMode=Graph),
        mla + "flashinfer_mla_sparse": NS(FlashInferMLASparseSM120Backend=object, _get_workspace_buffer=None),
        mla + "flashinfer_mla_sparse_sm120": NS(FlashInferMLASparseSM120Impl=object),
        mla + "sparse_utils": NS(flat_kv_row_view=None, triton_convert_req_index_to_global_index=None),
    }
    if "torch" not in sys.modules:
        modules["torch"] = NS()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    name = "tessera.serving.glm53_nope"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(serving, "glm53_nope", None, raising=False)
    gate = import_module("tessera.serving.glm53_nope")
    monkeypatch.setattr(gate, "_runner_sha256", lambda: gate._GRAPH_RUNNER_SHA256)
    yield gate
    sys.modules.pop(name)


def check_mtp():
    """Exercise the unchanged #695 policy cases with the same CPU imports."""
    path = Path(__file__).with_name("test_serving_glm53_nope.py")
    with pytest.MonkeyPatch.context() as patch:
        patch.delitem(sys.modules, path.stem, raising=False)
        try:
            return pytest.main([str(path), "--noconftest", "-p", "no:cacheprovider", "-v", "-k",
                                "drafter or speculative or test_a_receipt_does_not_speak_for_another_max_model_len "
                                "or dflash_is_refused"])
        finally:
            sys.modules.pop(path.stem, None)
