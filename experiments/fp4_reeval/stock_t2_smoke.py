"""Run in the inspected vLLM image with the Tessera general plugin installed."""
import json
import sys

from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu_worker import Worker


class CounterWorker(Worker):
    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        self.layers = {name: layer for name, layer in self.get_model().named_modules()
                       if hasattr(getattr(layer, "quant_method", None), "stock_t2")}
        assert len(self.layers) == 22, list(self.layers)
        for layer in self.layers.values():
            layer.quant_method.stock_t2.enable_attestation()

    def observe_requests(self):
        self.full_replays = 0
        manager = self.model_runner.cudagraph_manager
        if manager is not None:
            replay = manager.run_fullgraph

            def observed(*args, **kwargs):
                result = replay(*args, **kwargs)
                self.full_replays += 1
                return result

            manager.run_fullgraph = observed
        return self.snapshot()

    def snapshot(self):
        from tessera.serving.telemetry import read_route

        result = {}
        for name, layer in self.layers.items():
            b = layer.quant_method.stock_t2
            result[name] = dict(calls=b.calls.tolist(), stages=b.stages.tolist(),
                                route=read_route(layer))
        return dict(layers=result, full_replays=self.full_replays)


def smoke(model, mode, path):
    eager = mode == "eager"
    llm = LLM(model=model, enforce_eager=eager, max_model_len=128, max_num_seqs=2,
              max_num_batched_tokens=128, enable_prefix_caching=False, gpu_memory_utilization=.35,
              worker_cls="stock_t2_smoke.CounterWorker", seed=42)
    before, = llm.collective_rpc("observe_requests")
    prompts = [[421, 672, 1024, 57]]
    params = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True, logprobs=1)
    output, = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
    after, = llm.collective_rpc("snapshot")
    sample, = output.outputs
    expected_tokens = len(prompts[0]) + len(sample.token_ids) - 1
    receipt = dict(mode=mode, prompt=prompts[0], tokens=sample.token_ids,
                   logprobs=[row[token].logprob for token, row in zip(sample.token_ids, sample.logprobs)],
                   expected_logical_rows=expected_tokens * 4, before=before, after=after)
    with open(path, "w") as f:
        json.dump(receipt, f, indent=2)
    assert len(sample.token_ids) == 6
    assert (after["full_replays"] > 0) == (not eager), after["full_replays"]
    for name, row in after["layers"].items():
        old = before["layers"][name]
        assert row["calls"][1] - old["calls"][1] == expected_tokens, name
        assert [v-u for u, v in zip(old["stages"], row["stages"])] == [expected_tokens * 4] * 4, name
        route = row["route"]
        assert (route["symbol"], route["decoder"], route["contract"], route["platform"], route["state"]) == (
            "tessera::stock_nvfp4_routed_moe_t2", "stock_nvfp4_multi_term_t2", "e2m1_group16_ue4m3_dynamic_t2",
            "sm_121", "served"), name


if __name__ == "__main__":
    smoke(*sys.argv[1:])
