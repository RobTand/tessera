"""Exercise DFlash graph admission and eager equivalence without a GPU or vLLM."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest

from tessera import graph_receipt as gr
from _glm53_nope import Graph, Mode, check_mtp, nope  # noqa: F401
from graph_receipt_population_support import _verifier_receipt


def _case(graph=Graph.FULL_DECODE_ONLY, *, mode=Mode.NONE, **options):
    receipt = _verifier_receipt()
    options = {"cudagraph_capture_sizes": list(range(1, 9)), "custom_ops": ["all"], **options}
    cc = dict(mode=mode.name, cudagraph_mode=graph.name, **options)
    receipt["arms"][0]["compilation_config"] = cc
    for arm in receipt["arms"] + receipt["eager_pool"]:
        arm["speculative_tokens"] = 7
    receipt["attests"][0].update(compilation_config=cc, speculative_tokens=7)
    scope = dict(image="example.invalid/fixture/vllm@sha256:" + "a" * 64,
                 model_config_sha256="d" * 64, tessera_src_sha256="b" * 64,
                 compilation_config=cc.copy(), fabric="none")
    serve = dict(scope, speculative_tokens=7, max_model_len=8448, max_num_seqs=8, tensor_parallel_size=1)
    assert set(serve) == set(gr.SCOPE_FIELDS)
    assert gr.verify(receipt, serve) is None
    hf = NS(model_type="glm5_next_text", kv_lora_rank=512, qk_nope_head_dim=256,
            qk_rope_head_dim=0, index_topk=2048, index_kpool=4)
    config = NS(model_config=NS(max_model_len=8448, hf_text_config=hf),
                parallel_config=NS(tensor_parallel_size=1), scheduler_config=NS(max_num_seqs=8),
                kernel_config=NS(enable_flashinfer_autotune=False, ir_op_priority=NS(
                    rms_norm=["vllm_c"], fused_add_rms_norm=["vllm_c"])), use_v2_model_runner=True,
                compilation_config=NS(mode=mode, cudagraph_mode=graph, **options,
                                      splitting_ops_contain_attention=lambda: False),
                speculative_config=NS(method="dflash", num_speculative_tokens=7),
                additional_config={"tessera_graph_scope": scope})
    return config, receipt


def _compatible(nope, monkeypatch, config, receipt):
    monkeypatch.setattr(nope, "_drafter_reason", lambda config: None)
    monkeypatch.setitem(nope._SPECULATIVE_GRAPH_RECEIPTS, nope._speculative_key(config), receipt)


def _refuses(nope, config):
    for check in (nope._config_reason, nope.eager_equivalence_gap):
        why = check(config)
        assert isinstance(why, str) and "dflash" in why, (check.__name__, why)


@pytest.mark.parametrize("graph", [g for g in Graph if g != Graph.NONE], ids=lambda g: g.name)
def test_only_a_matching_receipt_admits_dflash_graphs(nope, monkeypatch, graph):
    config, receipt = _case(graph)
    key = nope._speculative_key(config)
    monkeypatch.setitem(nope._SPECULATIVE_GRAPH_RECEIPTS, key, receipt)
    assert "cannot load a DFlash" in nope._config_reason(config)
    monkeypatch.setattr(nope, "_drafter_reason", lambda config: None)
    nope._SPECULATIVE_GRAPH_RECEIPTS[key] = None
    _refuses(nope, config)
    nope._SPECULATIVE_GRAPH_RECEIPTS[key] = receipt
    assert nope._config_reason(config) is None
    assert nope.eager_equivalence_gap(config) is None
    receipt["arms"][0]["passes"][1]["members"] -= 1
    _refuses(nope, config)
    del nope._SPECULATIVE_GRAPH_RECEIPTS[key]
    _refuses(nope, config)
    config.compilation_config.cudagraph_mode = Graph.NONE
    assert nope._config_reason(config) is None
    assert nope.eager_equivalence_gap(config) is None


@pytest.mark.parametrize("field", gr.SCOPE_FIELDS)
def test_receipt_must_match_the_live_serve(nope, monkeypatch, field):
    config, receipt = _case()
    scope = config.additional_config["tessera_graph_scope"]
    if field == "speculative_tokens":
        config.speculative_config.num_speculative_tokens = 1
    elif field == "max_model_len":
        config.model_config.max_model_len = 4096
    elif field == "max_num_seqs":
        config.scheduler_config.max_num_seqs = 4
    elif field == "tensor_parallel_size":
        config.parallel_config.tensor_parallel_size = 2
    elif field == "compilation_config":
        config.compilation_config.cudagraph_mode = Graph.PIECEWISE
    else:
        scope[field] = "socket" if field == "fabric" else "c" * 64
    _compatible(nope, monkeypatch, config, receipt)
    _refuses(nope, config)


@pytest.mark.parametrize("damage", [
    "schema", "malformed", "forged", "mixed", "fabric", "missing scope", "extra option",
    "stale sizes", "dynamic",
])
def test_invalid_receipt_cannot_claim_admission_or_equivalence(nope, monkeypatch, damage):
    config, receipt = _case()
    if damage == "schema":
        receipt["schema"] = gr.SCHEMA_V1
    elif damage == "malformed":
        receipt["arms"] = 1
    elif damage == "forged":
        receipt["arms"][0]["graph"]["processes"].clear()
    elif damage == "mixed":
        receipt["eager_pool"][1]["max_num_seqs"] = 4
    elif damage == "fabric":
        receipt["eager_pool"][0]["fabric"] = "roce"
    elif damage == "missing scope":
        config.additional_config.clear()
    elif damage == "extra option":
        config.additional_config["tessera_graph_scope"]["compilation_config"]["custom_ops"] = ["none"]
    elif damage == "stale sizes":
        receipt["arms"][0]["compilation_config"]["cudagraph_capture_sizes"] = [8]
        config.additional_config["tessera_graph_scope"]["compilation_config"]["cudagraph_capture_sizes"] = [8]
    else:
        config.speculative_config.num_speculative_tokens_per_batch_size = [(1, 4, 2)]
    _compatible(nope, monkeypatch, config, receipt)
    _refuses(nope, config)


def test_legacy_receipt_keys_still_work_for_mtp_only(nope, monkeypatch, capsys):
    with capsys.disabled():
        assert check_mtp() == pytest.ExitCode.OK
    config, _ = _case()
    _compatible(nope, monkeypatch, config, None)
    _refuses(nope, config)


def test_runner_refusal_names_dflash_even_with_valid_receipt(nope, monkeypatch):
    config, receipt = _case()
    _compatible(nope, monkeypatch, config, receipt)
    config.use_v2_model_runner = False
    reason = nope._config_reason(config)
    assert "dflash" in reason and "V2 model runner" in reason


@pytest.mark.parametrize("field,value", [
    ("cudagraph_capture_sizes", [8, 64]), ("custom_ops", ["none"]),
    ("pass_config", {"fuse_norm_quant": True}), ("splitting_ops", ["vllm::unified_attention"]),
    ("decode_cudagraph_capture_request_sizes", [1, 8]), ("max_cudagraph_capture_size", 64),
    ("max_decode_cudagraph_capture_tokens", 32), ("max_decode_cudagraph_capture_requests", 4),
    ("use_breakable_cudagraph", True),
])
def test_dflash_refuses_undeclared_active_options(nope, monkeypatch, field, value):
    config, receipt = _case()
    _compatible(nope, monkeypatch, config, receipt)
    assert nope._config_reason(config) is None
    receipt["arms"][0]["compilation_config"].pop(field, None)
    config.additional_config["tessera_graph_scope"]["compilation_config"].pop(field, None)
    setattr(config.compilation_config, field, value)
    _refuses(nope, config)


@pytest.mark.parametrize("options,expected", [
    ({"cudagraph_capture_sizes": [8, 64]}, "target verification and draft prefill: [16, 24, 32, 40, 48, 56]"),
    ({"mode": Mode.VLLM_COMPILE, "custom_ops": ["none"]}, "custom_ops resolves to ['none']"),
    ({"custom_ops": ["none"]}, "custom_ops resolves to ['none']"),
])
def test_verified_dflash_still_reports_arithmetic_gaps(nope, monkeypatch, options, expected):
    config, receipt = _case(**options)
    _compatible(nope, monkeypatch, config, receipt)
    assert nope._config_reason(config) is None
    gap = nope.eager_equivalence_gap(config)
    assert gap is not None and expected in gap


def test_dflash_matches_resolved_pass_config(nope, monkeypatch):
    @dataclass
    class PassConfig:
        fuse_norm_quant: bool

    config, receipt = _case(pass_config={"fuse_norm_quant": True})
    _compatible(nope, monkeypatch, config, receipt)
    config.compilation_config.pass_config = PassConfig(True)
    assert nope._config_reason(config) is None
    config.compilation_config.pass_config = PassConfig(False)
    _refuses(nope, config)
