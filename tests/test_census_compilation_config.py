"""The census can hand vLLM a compilation_config, and says what compiled attests.

THE DEFECT THIS PINS (#704).  ``--compiled`` built ``LLM(enforce_eager=False)``
with no ``compilation_config``, so vLLM defaulted to VLLM_COMPILE with
FULL_AND_PIECEWISE graphs, which ``glm53_nope`` refuses for any graph mode but
FULL_DECODE_ONLY: a compiled GLM-5.3 census stopped at engine start.  The
receipt also said nothing about the limit of a compiled observation: routes
that ran, with shapes unattested.

THE FAIL-BEFORE.  On the pre-change tree ``compilation_kwargs`` does not exist
and ``--compilation-config`` is not an argument, so these tests fail at
attribute lookup and at parse.  No GPU or vLLM is needed.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tessera.serving.runtime_image import container_env, resolve  # noqa: E402

IMAGE = "example/runtime@sha256:" + "1" * 64
CONFIG = '{"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY"}'
GRAPH_ONLY = '{"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}'
GRAPH_ONLY_INT = '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'


def _tool():
    spec = importlib.util.spec_from_file_location(
        "census_compilation_under_test", ROOT / "tools" / "tessera_route_census.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(*argv):
    env = container_env(resolve(IMAGE, inspector=lambda _ref: {
        "present": True, "local_id": "sha256:" + "ab" * 32,
        "repo_digests": [IMAGE]}))
    return _tool().parse_args(
        ["/model", "/out.json", "--runtime-image", IMAGE,
         "--gpu-memory-utilization", "0.2", *argv], env=env)


def test_default_command_line_passes_no_compilation_config():
    assert _tool().compilation_kwargs(_args("--compiled")) == {}


def test_compilation_config_reaches_the_engine_unchanged():
    args = _args("--compiled", "--compilation-config", CONFIG)
    assert _tool().compilation_kwargs(args) == {
        "compilation_config": {"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY"}}


def test_receipt_records_the_config_and_the_route_only_limit():
    source = (ROOT / "tools" / "tessera_route_census.py").read_text()
    assert '"compilation_config": args.compilation_config,' in source
    assert "routes_only_shapes_unattested" in source
    assert "**compilation_kwargs(args)" in source


@pytest.mark.parametrize("bad", ["not json", "[1, 2]", '"str"'])
def test_a_non_object_is_a_usage_error_before_any_load(bad, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _args("--compiled", "--compilation-config", bad)
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "not valid JSON" in err or "must be a JSON object" in err


def test_eager_with_a_compilation_config_is_refused(capsys):
    with pytest.raises(SystemExit) as excinfo:
        _args("--compilation-config", CONFIG)
    assert excinfo.value.code == 2
    assert "requires --compiled" in capsys.readouterr().err


def test_graph_only_compilation_config_parses_as_compiled_engine_mode():
    """Mode NONE keeps CUDA graphs but runs no Torch trace (issue #1062)."""
    args = _args("--compiled", "--compilation-config", GRAPH_ONLY)
    assert args.compiled is True
    assert args.execution_mode == "compiled"
    assert tool_torch_trace(args) is False


def test_graph_only_int_mode_parses_without_a_torch_trace():
    args = _args("--compiled", "--compilation-config", GRAPH_ONLY_INT)
    assert args.execution_mode == "compiled"
    assert tool_torch_trace(args) is False


def test_real_torch_trace_stays_active_without_a_disabling_config():
    assert tool_torch_trace(_args("--compiled")) is True
    assert tool_torch_trace(_args("--compiled", "--compilation-config", CONFIG)) is True


def tool_torch_trace(args):
    """The trace flag the census checks read, derived once per run."""
    return _tool().torch_trace_active(
        compiled=args.compiled, compilation_config=args.compilation_config)

def test_torch_compile_detector_names_only_disabled_mode():
    tool = _tool()
    assert tool.torch_compile_disabled_by_config({"mode": "NONE"}) is True
    assert tool.torch_compile_disabled_by_config({"mode": "none"}) is True
    assert tool.torch_compile_disabled_by_config({"mode": 0}) is True
    assert tool.torch_compile_disabled_by_config({"mode": 3}) is False
    assert tool.torch_compile_disabled_by_config({}) is False
    assert tool.torch_compile_disabled_by_config(None) is False


# --- retained R768 receipts: the CPU regression proof (issue #1062) ---
#
# The two existing GPU actions stay successful census executions with a refused
# graph verdict. They establish no admission. These tests replay the retained
# receipts' own records through the fixed checks. No GPU or vLLM is needed.


def _retained(name):
    """The retained served-window receipt, or a skip naming its root."""
    import box_artifacts

    return box_artifacts.skip_now(
        "measurements", "tp2-served-census-sol-20261007", "served-window", name)


def _replay(receipt, *, compilation_config, shapes=None):
    """The fixed validator's problems for a retained receipt's own records."""
    from tessera.serving.contract import CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE
    from tessera.serving.scheme import TESSERA_FAMILIES

    tool = _tool()
    ranks = receipt.get("ranks") or []
    world = (receipt.get("topology") or {}).get("observed_world_size", 1) or 1
    phases = sorted(receipt["records"])
    platform = receipt["device"]["platform_token"]
    runtime_image = receipt["runtime"]["image"]
    if ranks:
        assert len(ranks) == world
        phases_by_rank = {phase: [rank["records"][phase] for rank in ranks]
                          for phase in phases}
        refusals = [rank.get("lane_refusals", {}) for rank in ranks]
        identities = [
            {"rank": rank.get("rank", i), "world_size": world,
             "platform_token": rank.get("platform_token", platform),
             "runtime_image": rank.get("runtime_image", runtime_image)}
            for i, rank in enumerate(ranks)
        ]
    else:
        phases_by_rank = {phase: [receipt["records"][phase]] for phase in phases}
        refusals = [receipt.get("lane_refusals", {})]
        identities = [{"rank": 0, "world_size": 1, "platform_token": platform, "runtime_image": runtime_image}]
    if shapes is not None:
        phases_by_rank = {
            phase: [{name: {**record, "shape": shapes[phase]}
                     for name, record in per_rank.items()}
                    for per_rank in per_ranks]
            for phase, per_ranks in phases_by_rank.items()}
    owners = receipt.get("record_owner", {})
    targets = sorted({target for mapping in owners.values()
                      for target in mapping.values()})
    (family,) = list(receipt.get("declared_families", {}))
    declared = {target: family for target in targets}
    first = next(record for per_ranks in phases_by_rank.values()
                 for per_rank in per_ranks for record in per_rank.values())
    pairs = {(record["symbol"], record.get("decoder"))
             for per_ranks in phases_by_rank.values()
             for per_rank in per_ranks for record in per_rank.values()}
    checked = tool.validate_census_observations(
        phases_by_rank=phases_by_rank, identities=identities,
        refusals_by_rank=refusals, declared=declared, declared_rungs={},
        phase_plan=tool.census_phase_plan(None),
        mode=receipt.get("env", {}).get("TESSERA_SERVE_MODE", ""),
        platform=receipt["device"]["platform_token"],
        runtime_image=receipt["runtime"]["image"],
        execution_mode=receipt["runtime"]["execution_mode"],
        compiled=receipt["compiled"], compilation_config=compilation_config,
        cells=[],
        contract_for={family: first["contract"]},
        expected=lambda fam, regime, kind, op: set(pairs),
        symbol_for={family: first["symbol"]},
        symbol_base=lambda symbol: symbol,
        families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=tuple(f"{name}:" for name in TESSERA_FAMILIES))
    return checked["problems"]


def test_retained_eager_receipt_stays_clean():
    """The retained eager control still validates with no problems."""
    receipt = json.loads(_retained("tp2-eager-served.json").read_text())
    assert receipt["problems"] == [] and receipt["verdict"] == "served"
    assert _replay(receipt, compilation_config=receipt.get("compilation_config")) == []


def test_retained_graph_receipt_refuses_without_m_star():
    """The retained capture is refused for its regime, not for M star."""
    receipt = json.loads(_retained("tp2-graph-served.json").read_text())
    assert "shape-polymorphic" in " ".join(receipt["problems"])
    problems = _replay(receipt, compilation_config=receipt.get("compilation_config"))
    joined = " ".join(problems)
    assert "shape-polymorphic" not in joined
    assert "does not exercise the declared regime" in joined
    assert "capture time" in joined and "no Python" in joined
    assert problems


def test_equal_capture_shapes_grant_no_logical_row_credit():
    """Even eager-matching concrete shapes state capture time only."""
    receipt = json.loads(_retained("tp2-graph-served.json").read_text())
    problems = _replay(
        receipt, compilation_config=receipt.get("compilation_config"),
        shapes={"prefill": "M64:N2048:K4096", "decode": "M1:N2048:K4096"})
    joined = " ".join(problems)
    assert "shape-polymorphic" not in joined
    assert "capture time" in joined and "no Python" in joined
    assert problems


def test_torch_compiled_receipt_still_requires_m_star():
    """The same concrete records under a real trace still need M star."""
    receipt = json.loads(_retained("tp2-graph-served.json").read_text())
    problems = _replay(
        receipt,
        compilation_config={"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY"})
    assert "shape-polymorphic" in " ".join(problems)


# --- graph_mode full_replay (tessera#702 B5, B5b) ---

MTP = '{"method": "mtp", "num_speculative_tokens": 1}'


def test_graph_mode_defaults_to_none_and_full_replay_needs_a_graph_only_serve(capsys):
    assert _args("--compiled", "--compilation-config", GRAPH_ONLY).graph_mode == "none"
    args = _args("--compiled", "--compilation-config", GRAPH_ONLY, "--graph-mode", "full_replay")
    assert args.graph_mode == "full_replay"
    for argv, needle in (
            ((), "needs --compiled"),
            (("--compiled",), "needs --compiled with compilation_config mode NONE"),
            (("--compiled", "--compilation-config", CONFIG), "mode NONE"),
            (("--compiled", "--compilation-config",
              '{"mode": "NONE", "cudagraph_mode": "FULL_AND_PIECEWISE"}'), "FULL_DECODE_ONLY")):
        with pytest.raises(SystemExit) as excinfo:
            _args(*argv, "--graph-mode", "full_replay")
        assert excinfo.value.code == 2
        assert needle in capsys.readouterr().err


def test_compiled_attestation_names_what_each_observation_attests():
    attest = _tool().compiled_attestation
    graph_only = json.loads(GRAPH_ONLY)
    assert attest(compiled=False, compilation_config=None) is None
    assert attest(compiled=True, compilation_config=None) == "routes_only_shapes_unattested"
    assert attest(compiled=True, compilation_config=graph_only) == "capture_time_shapes_unattested"
    assert (attest(compiled=True, compilation_config=graph_only, graph_mode="full_replay")
            == "capture_time_launches_replay_by_graph_receipt")


def test_a_body_only_mtp_census_parses_without_draft_routes(capsys):
    """Qwen4's MTP draft is BF16 pass-through: no draft routes to observe, M = k+1 = 2."""
    args = _args("--compiled", "--compilation-config", GRAPH_ONLY, "--graph-mode", "full_replay",
                 "--speculative-config", MTP, "--prompt-tokens", "64")
    assert args.speculative_config == {"method": "mtp", "num_speculative_tokens": 1}
    assert args.draft_routes is False
    plan = _tool().census_phase_plan(args.speculative_config, prompt_tokens=64)
    assert plan["expected_m"] == {"prefill": 64, "decode": 2}
    for argv, needle in ((("--speculative-config", '{"method": "ngram"}'), "method mtp"),
                         (("--speculative-config", MTP, "--prompt-tokens", "2"), "k+1"),
                         (("--draft-batch-prompts", "2"), "requires --draft-routes")):
        with pytest.raises(SystemExit):
            _args(*argv)
        assert needle in capsys.readouterr().err


def _graph_only_problems(graph_mode, extra_declared=()):
    """The problems a graph-only capture's own concrete records raise under ``graph_mode``."""
    from tessera.serving.contract import PAYLOAD_FAMILY_BY_ROUTE

    tool = _tool()
    route = next(iter(PAYLOAD_FAMILY_BY_ROUTE))
    pair = ("tessera::fused_window_dense", "native")

    def record(m):
        return {"kind": "dense", "policy": f"{route}:resident", "state": "served",
                "contract": "c", "symbol": pair[0], "decoder": pair[1],
                "shape": f"M{m}:N4096:K4096"}

    checked = tool.validate_census_observations(
        phases_by_rank={"prefill": [{"model.proj": record(64)}],
                        "decode": [{"model.proj": record(1)}]},
        identities=[{"rank": 0, "world_size": 1, "platform_token": "sm_121",
                     "runtime_image": IMAGE}],
        refusals_by_rank=[{}], declared={"model.proj": route, **dict.fromkeys(extra_declared, route)},
        declared_rungs={},
        phase_plan=tool.census_phase_plan(None), mode="resident", platform="sm_121",
        runtime_image=IMAGE, execution_mode="compiled", compiled=True,
        compilation_config=json.loads(GRAPH_ONLY), graph_mode=graph_mode, cells=[],
        contract_for={route: "c"}, expected=lambda *a: {pair}, symbol_for={route: pair[0]},
        symbol_base=lambda symbol: symbol, families_by_route=PAYLOAD_FAMILY_BY_ROUTE,
        policy_prefixes=(f"{route}:",))
    return " ".join(checked["problems"])


def test_full_replay_lifts_the_capture_time_refusal_only_under_its_own_graph_mode():
    """Under graph_mode none a capture states capture time only; under full_replay its
    launches join full_replay cells and the graph receipt attests the replay."""
    assert "capture time" in _graph_only_problems("none")
    assert "capture time" not in _graph_only_problems("full_replay")


def test_a_body_only_mtp_census_refuses_a_declared_draft_target():
    """A body-only census observes no draft, so a Tessera draft target cannot pass silently."""
    assert "report no route" not in _graph_only_problems("full_replay")
    assert "report no route" in _graph_only_problems("full_replay", ("mtp.layers.0.proj",))


def test_the_replay_control_refuses_a_generation_step_that_ran_python():
    """Under full_replay the capture read stands for generation only if generation replayed:
    after a fresh control request every record must still hold the control's prefill."""
    control = _tool().replay_control_problems
    prefill = {"a": {"shape": "M63:N8:K8"}, "b": {"shape": "M63:N8:K8"}}
    assert control([prefill], prompt_m=63, generated_tokens=4) == []
    ran = control([{**prefill, "b": {"shape": "M1:N8:K8"}}], prompt_m=63, generated_tokens=4)
    assert len(ran) == 1 and "b last ran Python at M1" in ran[0] and "did not replay" in ran[0]
    assert "no generation step ran" in control([prefill], prompt_m=63, generated_tokens=1)[0]
    assert "canonical" in control([{"a": {"shape": "M*:N8:K8"}}], prompt_m=63,
                                  generated_tokens=4)[0]
    two = control([prefill, {"a": {"shape": "M2:N8:K8"}}], prompt_m=63, generated_tokens=4)
    assert two and two[0].startswith("rank 1 replay control: a last ran Python at M2")


def _toy_cudagraph_utils():
    """vLLM dae9b505a's capture shape: warm-up, then forward_fn(FULL) inside the capture, per
    descriptor; ModelCudaGraphManager reaches the base loop through super()."""
    full, none = NS(name="FULL"), NS(name="NONE")

    class CudaGraphManager:
        def __init__(self, descs):
            self.descs = descs

        def capture(self, create_forward_fn):
            for desc in self.descs:
                create_forward_fn(desc)(none)        # warm-up
                create_forward_fn(desc)(full)        # the capture

    class ModelCudaGraphManager(CudaGraphManager):
        def capture(self, model):
            def create(desc):
                return lambda mode: model.forward(desc.num_tokens)
            super().capture(create)

    return NS(CudaGraphManager=CudaGraphManager, ModelCudaGraphManager=ModelCudaGraphManager)


def test_full_replay_records_each_full_capture_before_the_post_capture_warmup():
    """vLLM dae9b505a runs an M1 dummy forward after capture_model; the generation phase must be
    the M2 capture, not whatever ran last. Only routes emitted inside the FULL forward count: a
    stale record written before it (compute_logits' lm_head at startup) is not the capture's."""
    from contextlib import contextmanager

    tool = _tool()
    utils = _toy_cudagraph_utils()
    sink = {"events": None}

    @contextmanager
    def observe():
        sink["events"] = []
        try:
            yield sink["events"]
        finally:
            sink["events"] = None

    class Model:
        def __init__(self):
            self.proj, self.lm_head, self.other = NS(), NS(), NS()

        def named_modules(self):
            return iter([("proj", self.proj), ("lm_head", self.lm_head)])

        def forward(self, m):
            if sink["events"] is not None:
                sink["events"].append((self.proj, {"shape": f"M{m}:N8:K8", "storage_id": "x"}))
                sink["events"].append((self.other, {"shape": "M9:N8:K8"}))  # not this model's

    model = Model()
    model.lm_head.stale = {"shape": "M64:N8:K8"}      # a record from before the capture
    captured = tool.install_capture_census(utils, observe=observe, fields=("shape",))
    utils.ModelCudaGraphManager([NS(num_tokens=2, num_reqs=1)]).capture(model)
    utils.CudaGraphManager([NS(num_tokens=9, num_reqs=1)]).capture(lambda d: lambda m: None)
    model.forward(1)                                  # the post-capture dummy run
    assert captured == {(2, 1): {"proj": {"shape": "M2:N8:K8"}}}
    assert tool.generation_capture(captured, 2) == {"proj": {"shape": "M2:N8:K8"}}
    with pytest.raises(SystemExit, match="no FULL capture of one request at M1"):
        tool.generation_capture(captured, 1)


def test_full_replay_needs_one_rank(capsys):
    with pytest.raises(SystemExit):
        _args("--compiled", "--compilation-config", GRAPH_ONLY, "--graph-mode", "full_replay",
              "--tensor-parallel-size", "2")
    assert "--tensor-parallel-size 1" in capsys.readouterr().err


def test_a_body_only_mtp_census_refuses_a_draft_that_runs_a_shared_tessera_lm_head():
    """vLLM dae9b505a can install the target's lm_head on the drafter: if that head is a Tessera
    module, a body-only census would not observe it running inside the draft."""
    tool = _tool()
    tessera_method = type("TesseraHeadMethod", (), {"__module__": "tessera.serving.head_route"})
    stock_method = type("UnquantizedLinearMethod", (), {"__module__": "vllm.model_executor"})
    modules = {"model.layers.0.mlp": NS(quant_method=stock_method()),
               "lm_head": NS(quant_method=tessera_method())}
    draft = NS(named_modules=lambda: iter(modules.items()))
    target = NS(modules=lambda: iter(()))
    worker = NS(get_draft_model=lambda: draft, get_model=lambda: target)
    names = tool.draft_tessera_modules(worker)
    assert names == ["lm_head"]
    problems = tool.body_only_draft_problems([names])
    assert len(problems) == 1 and "['lm_head']" in problems[0] and "--draft-routes" in problems[0]
    del modules["lm_head"]
    assert tool.body_only_draft_problems([tool.draft_tessera_modules(worker)]) == []


def test_a_draft_module_that_is_the_targets_own_is_covered_by_the_target_census():
    """tessera#2747: the draft runs the target's Tessera head and embedding as the same objects;
    the body census observes them, so the draft inspection does not refuse them."""
    tool = _tool()
    tessera_method = type("TesseraHeadMethod", (), {"__module__": "tessera.serving.head_route"})
    shared_head, shared_embed, own, shared_other = (NS(quant_method=tessera_method())
                                                     for _ in range(4))
    draft_modules = {"lm_head": shared_head, "model.embed_tokens": shared_embed,
                     "model.layers.40.mlp.experts": own, "model.fc_hidden": shared_other}
    draft = NS(named_modules=lambda: iter(draft_modules.items()))
    target = NS(modules=lambda: iter((shared_head, shared_embed, shared_other)))
    names = tool.draft_tessera_modules(NS(get_draft_model=lambda: draft, get_model=lambda: target))
    # Only the vocabulary slots are exempt; a shared object anywhere else is still refused.
    assert names == ["model.fc_hidden", "model.layers.40.mlp.experts"]


def test_an_mtp_census_under_a_torch_trace_is_refused(capsys):
    """A trace records M*, so nothing would back the receipt's generation_step_m = 2."""
    for argv in (("--compiled",), ("--compiled", "--compilation-config", CONFIG)):
        with pytest.raises(SystemExit):
            _args(*argv, "--speculative-config", MTP)
        assert "needs concrete shapes" in capsys.readouterr().err
    assert _args("--compiled", "--compilation-config", GRAPH_ONLY,
                 "--speculative-config", MTP).speculative_config["num_speculative_tokens"] == 1
