"""Shared fixtures for glm53 graphs tests."""
from __future__ import annotations
from types import SimpleNamespace as NS
from tessera.serving import glm53_graphs as gg
TOPK = 2048          # GLM-5.3's index_topk
RELEASE_LEN = 8448   # the release serve's max_model_len


class _Indexer:
    """GLM's host branch: the causal fill at ``max_seq_len <= index_topk``, else logits + top-k."""

    @staticmethod
    def branch(max_seq_len):
        return "fill" if max_seq_len <= TOPK else "topk"


def _toy_vllm():
    """A toy ``cudagraph_utils`` / ``mamba_hybrid`` / speculator trio with vLLM's capture semantics."""
    model_states = NS()
    model_states.build_attn_metadata = lambda **kw: NS(
        max_seq_len=kw["max_seq_len"], branch=_Indexer.branch(kw["max_seq_len"]))

    class State:
        max_model_len = RELEASE_LEN

        def prepare_attn(self, *, for_capture, step_max_seq_len=None):
            # MambaHybridModelState.prepare_attn: the worst case at capture, the step's otherwise.
            seq = self.max_model_len if for_capture else step_max_seq_len
            return model_states.build_attn_metadata(max_seq_len=seq,
                                                    for_cudagraph_capture=for_capture)

    class CudaGraphManager:
        def __init__(self, descs):
            self.graphs, self._graphs_captured, self.descs = {}, False, descs

        def capture(self, create_forward_fn):
            for desc in self.descs:
                assert desc not in self.graphs, "Graph already captured"
                # The "graph" is the branch the capture-time forward took: a replay re-runs no Python.
                self.graphs[desc] = create_forward_fn(desc).branch
            self._graphs_captured = True

        def run_fullgraph(self, desc):
            return self.graphs[desc]

        def release_graphs(self):
            self.graphs.clear()
            self._graphs_captured = False

    class ModelCudaGraphManager(CudaGraphManager):
        def capture(self, model, model_state):
            super().capture(lambda desc: model_state.prepare_attn(for_capture=True))

    class SpeculatorCudaGraphManager(CudaGraphManager):
        def capture(self, forward_fn, model_state):
            super().capture(lambda desc: model_state.prepare_attn(for_capture=True))

    utils = NS(CudaGraphManager=CudaGraphManager, ModelCudaGraphManager=ModelCudaGraphManager,
               _extrapolate_full_graph_memory=lambda samples, total: total)
    return utils, model_states, SpeculatorCudaGraphManager, State


class _Model:
    def __init__(self, *topks):
        self._mods = [type("SparseAttnIndexerKpool", (), {"topk_tokens": t})() for t in topks]

    def modules(self):
        return iter(self._mods)


def _install(monkeypatch):
    utils, states, spec_cls, state_cls = _toy_vllm()
    monkeypatch.setattr(gg, "_STATE", NS(installed=True, bounds=(TOPK, RELEASE_LEN),
                                         capture_bound=None, bound_applied=False,
                                         step_max_seq_len=None))
    monkeypatch.setattr(gg, "REPLAYS", type(gg.REPLAYS)())
    monkeypatch.setattr(gg, "CAPTURED", {})
    states.build_attn_metadata = gg._record_build(states.build_attn_metadata)
    gg._patch_managers(utils, (utils.ModelCudaGraphManager, spec_cls))
    return utils, spec_cls, state_cls
