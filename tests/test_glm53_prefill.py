"""CPU checks for ``tessera.serving.glm53_prefill``.

Two threads stand in for the tensor-parallel ranks. The tests compare the
sequence-parallel forward with the stock forward at even and odd token counts.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import threading
from types import SimpleNamespace as NS

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tessera.serving import glm53_prefill as gp
from tessera.serving.flags import reset_for_tests


from glm53_prefill_support import (
    _hc_contract, _hc_expand, _NoCuda, _ops, _run, _stack, _token_linear, H, N, stock_forward,
    TwoRanks,
)


@pytest.fixture(autouse=True)
def _reset_prefill_flag_latches():
    flags = ("TESSERA_GLM53_SP_MHC", "TESSERA_GLM53_KDA_CONV_SPLIT")
    for flag in flags:
        reset_for_tests(flag)
    yield
    for flag in flags:
        reset_for_tests(flag)


# ------------------------------------------------------------------ config stand-ins


def _config(**over):
    par = dict(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
               distributed_executor_backend="mp",
               enable_expert_parallel=False, use_sequence_parallel_moe=False,
               decode_context_parallel_size=1, prefill_context_parallel_size=1)
    par.update(over.pop("parallel", {}))
    arch = over.pop("architectures", ["Glm5NextForConditionalGeneration"])
    text = NS(mhc=over.pop("mhc", True))
    cfg = NS(model_config=NS(hf_config=NS(architectures=arch, text_config=text)),
             parallel_config=NS(**par),
             compilation_config=NS(custom_ops=["none"]),
             scheduler_config=NS(max_num_batched_tokens=2048),
             speculative_config=over.pop("speculative", None))
    assert not over
    return cfg


def test_sp_eligible_config_has_no_decline_reason(monkeypatch):
    monkeypatch.delenv("TESSERA_GLM53_SP_MHC_SPEC", raising=False)
    assert gp.sp_decline_reasons(_config()) == []


@pytest.mark.parametrize("over, needle", [
    ({"parallel": {"tensor_parallel_size": 1}}, "tensor_parallel_size 1"),
    ({"parallel": {"tensor_parallel_size": 4}}, "tensor_parallel_size 4"),
    ({"parallel": {"distributed_executor_backend": "ray"}}, "executor_backend mp"),
    ({"parallel": {"pipeline_parallel_size": 2}}, "pipeline_parallel_size 2"),
    ({"parallel": {"data_parallel_size": 2}}, "data_parallel_size 2"),
    ({"parallel": {"enable_expert_parallel": True}}, "expert parallelism"),
    ({"parallel": {"use_sequence_parallel_moe": True}}, "sequence-parallel MoE"),
    ({"parallel": {"decode_context_parallel_size": 2}}, "decode_context_parallel_size"),
    ({"parallel": {"prefill_context_parallel_size": 2}}, "prefill_context_parallel_size"),
    ({"mhc": False}, "mHC off"),
    ({"architectures": ["DeepseekV4ForCausalLM"]}, "not a Glm5Next"),
])
def test_sp_declines(monkeypatch, over, needle):
    monkeypatch.delenv("TESSERA_GLM53_SP_MHC_SPEC", raising=False)
    reasons = gp.sp_decline_reasons(_config(**over))
    assert any(needle in r for r in reasons), reasons


def test_sp_speculative_needs_the_opt_in(monkeypatch):
    monkeypatch.delenv("TESSERA_GLM53_SP_MHC_SPEC", raising=False)
    cfg = _config(speculative=NS(method="mtp"))
    assert any("speculative" in r for r in gp.sp_decline_reasons(cfg))
    monkeypatch.setenv("TESSERA_GLM53_SP_MHC_SPEC", "1")
    assert gp.sp_decline_reasons(cfg) == []


def test_sp_mode_rejects_unknown(monkeypatch):
    monkeypatch.setenv("TESSERA_GLM53_SP_MHC", "sometimes")
    with pytest.raises(ValueError):
        gp.sp_mode()


def test_mode_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("TESSERA_GLM53_SP_MHC", "off")
    assert gp.install_sp_mhc(_config()) is False


def test_sp_mode_defaults_off(monkeypatch):
    # Exact SP forces the full batch's split. It remains opt-in, so a serve
    # that does not ask for it runs the stock forward.
    monkeypatch.delenv("TESSERA_GLM53_SP_MHC", raising=False)
    assert gp.sp_mode() == "off"
    assert gp.install_sp_mhc(_config()) is False


# ------------------------------------------------------------------- source identity


def test_source_identity_matches_only_inspected_bytes(tmp_path, monkeypatch):
    files = []
    for i, name in enumerate(gp.SP_MODULES):
        f = tmp_path / f"m{i}.py"
        f.write_bytes(f"# {name}\n".encode())
        files.append(f)
    mods = tuple(NS(__name__=n, __file__=str(f)) for n, f in zip(gp.SP_MODULES, files))
    interface, why = gp._match_interface(mods)
    assert interface is None and "no inspected interface matches" in why
    digests = tuple(hashlib.sha256(f.read_bytes()).hexdigest() for f in files)
    monkeypatch.setattr(gp, "_INTERFACES", (gp._Interface("test", digests),))
    interface, why = gp._match_interface(mods)
    assert interface is not None and interface.name == "test" and why == ""
    files[2].write_bytes(b"# edited\n")
    assert gp._match_interface(mods)[0] is None


def test_pinned_interface_names_every_module():
    for interface in gp._INTERFACES:
        assert len(interface.digests) == len(gp.SP_MODULES)
        assert all(len(d) == 64 for d in interface.digests)


# ----------------------------------------------------------------------- threshold


def _row(t, saving, cost):
    return {"tokens": t, "saving_ms_per_layer": saving, "cost_ms_per_layer": cost}


def test_t_star_is_the_start_of_the_winning_tail():
    rows = [_row(16, 0.01, 0.05), _row(64, 0.04, 0.05), _row(256, 0.2, 0.06),
            _row(1024, 0.8, 0.07), _row(2048, 1.6, 0.08)]
    assert gp.choose_t_star(rows) == 256


def test_t_star_ignores_an_isolated_early_win():
    rows = [_row(16, 0.2, 0.05), _row(64, 0.01, 0.05), _row(256, 0.2, 0.06)]
    assert gp.choose_t_star(rows) == 256


def test_t_star_infinite_when_sp_never_pays():
    assert math.isinf(gp.choose_t_star([_row(64, 0.0, 0.1), _row(2048, 0.05, 0.1)]))
    assert math.isinf(gp.choose_t_star([]))


def test_state_decisions():
    s = gp.SpState("auto", 2048, 2)
    assert not s.use_sp(4096) and s.wants_measurement()
    s.t_star = 256
    assert s.use_sp(256) and not s.use_sp(255) and not s.wants_measurement()
    f = gp.SpState("force", 2048, 2)
    assert f.use_sp(2) and not f.use_sp(1) and not f.wants_measurement()
    # SP is armed only by a completed pass, and never under capture.
    assert not f.begin_pass(8, capturing=False, exact=True) and not f.ready  # pass 1: never SP
    assert f.begin_pass(8, capturing=False, exact=True) and f.ready          # pass 2
    assert not f.begin_pass(8, capturing=True, exact=True)    # a capture: stock sequence
    assert not f.begin_pass(8, capturing=False, exact=False)  # not exact: stock, whatever T*


# --------------------------------------------------------------- two-rank stand-in


@pytest.mark.parametrize("tokens", [8, 7])
def test_mhc_fixture_is_exact_across_token_partitions(tokens):
    """Toy projections and mHC must preserve each token's arithmetic across partitions."""
    layer = _stack(TwoRanks())[0]
    gen = torch.Generator().manual_seed(7)
    residual = _hc_expand(torch.randn(tokens, H, generator=gen, dtype=torch.float64), N)
    args = (layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
    kwargs = dict(norm_weight=layer.input_layernorm.weight.data,
                  norm_eps=layer.input_layernorm.variance_epsilon)
    full = (*layer.hc_pre(residual, *args, **kwargs), _token_linear(residual.flatten(1), args[0]))
    per_token = [(*layer.hc_pre(row[None], *args, **kwargs), _token_linear(row.flatten()[None], args[0]))
                 for row in residual]
    for index, actual in enumerate(full):
        expected = torch.cat([result[index] for result in per_token])
        assert torch.equal(actual, expected), (index, (actual - expected).abs().max())


def _tensor_arg_sigs(value):
    if isinstance(value, torch.Tensor):
        return ((tuple(value.shape), tuple(value.stride()), value.dtype),)
    if isinstance(value, (tuple, list)):
        out = ()
        for item in value:
            out += _tensor_arg_sigs(item)
        return out
    return ()


def _is_structural_op(func):
    if func in (torch.ops.aten.cat.default, torch.ops.aten.stack.default):
        return True
    returns = func._schema.returns
    return bool(returns) and all(
        ret.alias_info is not None and not ret.alias_info.is_write
        for ret in returns
    )


def _trace_non_structural_ops(fn):
    counts = Counter()

    class _Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if not _is_structural_op(func):
                sigs = _tensor_arg_sigs(args) + _tensor_arg_sigs(tuple(kwargs.values()))
                counts[(str(func), sigs)] += 1
            return func(*args, **kwargs)

    with _Mode():
        out = fn()
    return out, counts


@pytest.mark.parametrize("tokens", [8, 7])
def test_toy_fixture_ops_dispatch_per_token_across_partitions(tokens):
    """Every toy fixture op must dispatch identical per-token ATen arithmetic across partitions."""
    ranks = TwoRanks()
    ranks.local.rank = 0
    layers = _stack(ranks)
    dense, moe = layers[0], layers[1]
    dense.self_attn.o_proj.reduce_results = False
    dense.mlp.down_proj.reduce_results = False
    moe.mlp.experts.moe_config.skip_final_all_reduce = True

    gen = torch.Generator().manual_seed(7)
    hidden = torch.randn(tokens, H, generator=gen, dtype=torch.float64)
    positions = torch.arange(tokens)
    residual = _hc_expand(hidden, N)
    attn_args = (dense.hc_attn_fn, dense.hc_attn_scale, dense.hc_attn_base)
    attn_kwargs = dict(norm_weight=dense.input_layernorm.weight.data,
                       norm_eps=dense.input_layernorm.variance_epsilon)
    post, comb, normed = dense.hc_pre(residual, *attn_args, **attn_kwargs)

    cases = (
        ("hc_pre", lambda s: dense.hc_pre(residual[s], *attn_args, **attn_kwargs)),
        ("hc_post", lambda s: (dense.hc_post(normed[s], residual[s], post[s], comb[s]),)),
        ("hc_fused_post_pre",
         lambda s: dense.hc_fused_post_pre(normed[s], residual[s], post[s], comb[s],
                                           *attn_args, **attn_kwargs)),
        ("hc_contract", lambda s: (_hc_contract(residual[s], N),)),
        ("self_attn", lambda s: (dense.self_attn(normed[s], positions[s]),)),
        ("dense_mlp", lambda s: (dense.mlp(normed[s]),)),
        ("moe_mlp", lambda s: (moe.mlp(normed[s]),)),
    )
    half = (tokens + 1) // 2
    for name, call in cases:
        full_out, full_ops = _trace_non_structural_ops(lambda call=call: call(slice(None)))
        halves_out = [call(slice(0, half)), call(slice(half, tokens))]
        one_out_0, one_ops = _trace_non_structural_ops(lambda call=call: call(slice(0, 1)))
        per_token_out = [one_out_0] + [call(slice(i, i + 1)) for i in range(1, tokens)]

        for index, actual in enumerate(full_out):
            from_halves = torch.cat([part[index] for part in halves_out])
            from_tokens = torch.cat([part[index] for part in per_token_out])
            assert torch.equal(actual, from_halves), (
                name, tokens, index, "halves", (actual - from_halves).abs().max(),
            )
            assert torch.equal(actual, from_tokens), (
                name, tokens, index, "per_token", (actual - from_tokens).abs().max(),
            )

        assert one_ops, (name, tokens)
        expected_ops = {op: count * tokens for op, count in one_ops.items()}
        batch_shaped = sorted(set(full_ops) - set(one_ops))
        assert dict(full_ops) == expected_ops, (
            f"{name} (tokens={tokens}) dispatched batch-shaped ATen ops: {batch_shaped}"
        )


@pytest.mark.parametrize("op", ["self_attn", "hc_post"])
def test_toy_fixture_rejects_mismatched_token_counts(op):
    """Toy fixture ops must fail closed rather than silently truncate mismatched batches."""
    ranks = TwoRanks()
    ranks.local.rank = 0
    layer = _stack(ranks)[0]
    layer.self_attn.o_proj.reduce_results = False

    gen = torch.Generator().manual_seed(7)
    hidden = torch.randn(8, H, generator=gen, dtype=torch.float64)
    if op == "self_attn":
        with pytest.raises(ValueError):
            layer.self_attn(hidden, torch.arange(7))
        with pytest.raises(ValueError):
            layer.self_attn(hidden[:7], torch.arange(8))
        return

    residual = _hc_expand(hidden, N)
    post, comb, normed = layer.hc_pre(
        residual, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
        norm_weight=layer.input_layernorm.weight.data,
        norm_eps=layer.input_layernorm.variance_epsilon,
    )
    for args in (
        (normed[:7], residual, post, comb),
        (normed, residual[:7], post, comb),
        (normed, residual, post[:7], comb),
        (normed, residual, post, comb[:7]),
    ):
        with pytest.raises(ValueError):
            layer.hc_post(*args)


class _Capturing:
    class cuda:  # noqa: N801
        @staticmethod
        def is_current_stream_capturing():
            return True


@pytest.mark.parametrize("tokens", [8, 7])
@pytest.mark.parametrize("mode", ["force", "below", "capture"])
def test_rebound_forward_equals_stock(tokens, mode):
    ref_ranks = TwoRanks()
    ref, _ = _run(ref_ranks, stock_forward, tokens)
    assert torch.equal(ref[0], ref[1])

    ranks = TwoRanks()
    states = [gp.SpState("force", 2048, 2) for _ in range(2)]
    for state in states:
        if mode == "below":
            state.t_star = tokens + 1  # every batch is below T*: the non-SP branch
    # Under capture the forced threshold is ignored: a graph holds the stock sequence.
    fwds = [gp.make_forward(stock_forward, _ops(ranks), state,
                            _Capturing if mode == "capture" else _NoCuda) for state in states]
    # Pass 1 is the profile run (prepares every layer, never SP); pass 2 is checked.
    got, stacks = _run(ranks, fwds, tokens, passes=2)
    for r in range(2):
        assert got[r].shape == ref[r].shape
        assert torch.equal(got[r], ref[r]), (mode, tokens, r, (got[r] - ref[r]).abs().max())
    n_layers = len(stacks[0])
    assert ref_ranks.calls["all_reduce"] == 2 * n_layers
    if mode == "force":
        # Pass 1 as stock; pass 2 per layer two all-gathers and two reduce-scatters, plus the final gather.
        assert ranks.calls == {"all_reduce": 2 * n_layers, "all_gather": 2 * n_layers + 1,
                               "reduce_scatter": 2 * n_layers}
        assert all(s.ready and s.pass_sp for s in states)
    else:
        assert ranks.calls == {"all_reduce": 4 * n_layers, "all_gather": 0, "reduce_scatter": 0}
        assert not any(s.pass_sp for s in states)
    for layer in stacks[0]:
        assert layer._tessera_sp_ready and layer.self_attn.o_proj.reduce_results is False
        if layer._mlp_is_moe:
            assert layer.mlp.experts.moe_config.skip_final_all_reduce is True
        else:
            assert layer.mlp.down_proj.reduce_results is False


def test_first_pass_is_never_sp_and_an_unpreparable_layer_declines_the_serve():
    """One layer fails its checks: it runs stock, the serve never takes SP, nothing raises."""
    ref, _ = _run(TwoRanks(), stock_forward, 8)
    ranks = TwoRanks()
    stacks = [_stack(ranks), _stack(ranks)]
    for layers in stacks:
        layers[2].mlp.experts._fused_output_is_reduced = True  # not the inspected MoE
    states = [gp.SpState("force", 2048, 2) for _ in range(2)]
    fwds = [gp.make_forward(stock_forward, _ops(ranks), st, _NoCuda) for st in states]
    got, _ = _run(ranks, fwds, 8, passes=3, stacks=stacks)
    for r in range(2):
        assert torch.equal(got[r], ref[r])
    n_layers = len(stacks[0])
    assert ranks.calls == {"all_reduce": 3 * 2 * n_layers, "all_gather": 0, "reduce_scatter": 0}
    for st, layers in zip(states, stacks):
        assert st.declined and "reduces its own output" in st.declined
        assert not st.ready and not st.pass_sp
        assert not layers[2].__dict__.get("_tessera_sp_ready")
        assert layers[2].mlp.experts.moe_config.skip_final_all_reduce is False  # untouched
        assert layers[2].self_attn.o_proj.reduce_results is True


def test_mtp_and_non_mhc_layers_take_the_stock_forward():
    seen = []
    state = gp.SpState("force", 2048, 2)
    fwd = gp.make_forward(lambda *a: seen.append(a) or "stock", NS(), state, _NoCuda)
    assert fwd(NS(mhc=True, is_mtp_layer=True), torch.arange(4), None) == "stock"
    assert fwd(NS(mhc=False, is_mtp_layer=False), torch.arange(4), None) == "stock"
    assert len(seen) == 2


def _layer_for_prepare(moe=True):
    ranks = TwoRanks()
    return _stack(ranks)[1 if moe else 0]


def test_prepare_fails_closed_on_unexpected_objects():
    layer = _layer_for_prepare()
    layer.self_attn.o_proj.reduce_results = False
    with pytest.raises(RuntimeError, match="o_proj.reduce_results"):
        gp.prepare_layer(layer)

    layer = _layer_for_prepare()
    layer.mlp.experts._fused_output_is_reduced = True
    with pytest.raises(RuntimeError, match="reduces its own output"):
        gp.prepare_layer(layer)

    layer = _layer_for_prepare()
    layer.mlp.experts.moe_config.skip_final_all_reduce = True
    with pytest.raises(RuntimeError, match="already skipped"):
        gp.prepare_layer(layer)

    layer = _layer_for_prepare()
    layer.mlp.experts.zero_expert_type = "identity"
    with pytest.raises(RuntimeError, match="parallel layout"):
        gp.prepare_layer(layer)

    layer = _layer_for_prepare(moe=False)
    layer.mlp.down_proj.reduce_results = False
    with pytest.raises(RuntimeError, match="down_proj"):
        gp.prepare_layer(layer)


class _CpuTorch:
    """The torch calls ``measure_t_star`` makes, on CPU float64."""
    bfloat16 = torch.float64
    float32 = torch.float64

    @staticmethod
    def randn(*shape, device=None, dtype=None):
        return torch.zeros(*shape, dtype=torch.float64)

    @staticmethod
    def full(shape, value, device=None, dtype=None):
        return torch.full(shape, value, dtype=torch.float64)


def test_measurement_picks_and_agrees_on_t_star(monkeypatch):
    """The measurement path on stand-in timings: both ranks end on the MAX."""
    ranks = TwoRanks()
    layer = _layer_for_prepare()
    monkeypatch.setattr(gp, "T_GRID", (8, 16))
    # Per grid count: mhc(T), mhc(T/2), all_reduce, all_gather, reduce_scatter.
    per_rank = {0: [1.0, 0.5, 0.1, 0.1, 0.1, 2.0, 1.0, 0.1, 0.1, 0.1],   # wins at 8 and 16
                1: [1.0, 0.99, 0.1, 0.1, 0.1, 2.0, 1.0, 0.1, 0.1, 0.1]}  # wins at 16 only
    states, errors = [None, None], []

    def worker(rank):
        ranks.local.rank = rank
        local_iter = iter(per_rank[rank])
        try:
            state = gp.SpState("auto", 16, 2)
            nonlocal_timings[rank] = local_iter
            gp.measure_t_star(layer, state, _ops(ranks), _CpuTorch, "cpu")
            states[rank] = state
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            ranks.barrier.abort()

    nonlocal_timings = {}

    def fake_median_rank(fn, torch_mod):
        return next(nonlocal_timings[ranks.rank])

    monkeypatch.setattr(gp, "_median_ms", fake_median_rank)
    threads = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=30)
    assert not errors, errors
    assert [len(s.table) for s in states] == [2, 2]
    assert states[0].t_star == states[1].t_star == 16


# ------------------------------------------------------------------------ exact SP


def _vllm_split_rule(block_k, k, grid_size, n_sms=48):
    """vLLM's ``compute_num_split`` on a 48-SM device (GB10), for checking real values."""
    split = n_sms // grid_size
    if k is not None:
        split = min(split, (-(-k // block_k)) // 4)
    return max(split, 1)


def test_split_forcer_is_stock_outside_and_the_full_batch_inside():
    f = gp.SplitForcer(_vllm_split_rule)
    k = 4 * 4096
    # The case the probe found: a 1024-token shard of a 2048-token batch splits 3, the batch 1.
    assert f(64, k, 1024 // 64) == 3
    with f.full_batch(2048):
        assert f(64, k, 1024 // 64) == _vllm_split_rule(64, k, 2048 // 64) == 1
        with f.full_batch(100):  # nested: cdiv(100, 64) = 2
            assert f(64, k, 1) == _vllm_split_rule(64, k, 2)
        assert f(64, k, 1024 // 64) == 1
        other = []
        th = threading.Thread(target=lambda: other.append(f(64, k, 1024 // 64)))
        th.start()
        th.join()
        assert other == [3]  # another thread keeps the stock rule
    assert f(64, k, 1024 // 64) == 3


def test_install_split_forcer_wraps_the_module_attribute_once():
    kernels = NS(compute_num_split=_vllm_split_rule)
    a = gp.install_split_forcer(kernels)
    b = gp.install_split_forcer(kernels)
    assert a is b and kernels.compute_num_split is a and a.stock is _vllm_split_rule


def test_shard_split_exact_follows_vllm_dispatch():
    asked = []

    def fused_config(tokens, hidden, n):  # vLLM's rule: the fused kernel up to 32 tokens
        asked.append((tokens, hidden, n))
        return None if tokens > 32 else (6, 8, 128)

    kernels = NS(mhc_fused_post_pre_split_config=fused_config)
    dg = NS(is_deep_gemm_supported=lambda: True)
    assert gp.shard_split_exact(kernels, dg, 2, 66, 4096, 4)        # shard 33
    assert asked == [(66, 4096, 4), (33, 4096, 4)]
    assert gp.shard_split_exact(kernels, dg, 2, 65, 4096, 4)        # padded shard 33
    assert not gp.shard_split_exact(kernels, dg, 2, 64, 4096, 4)    # shard 32: fused kernel
    assert not gp.shard_split_exact(kernels, dg, 2, 8, 4096, 4)
    no_dg = NS(is_deep_gemm_supported=lambda: False)
    assert not gp.shard_split_exact(kernels, no_dg, 2, 4096, 4096, 4)  # no split-k at all


def _record(obj, name, log, ranks, tag):
    fn = getattr(obj, name)

    def wrapped(*args, **kwargs):
        log.append((ranks.rank, tag, getattr(ranks.local, "forced", None)))
        return fn(*args, **kwargs)
    setattr(obj, name, wrapped)


@pytest.mark.parametrize("tokens", [8, 7])
def test_sp_pass_runs_only_the_mhc_calls_at_the_full_batch_split(tokens):
    ref, _ = _run(TwoRanks(), stock_forward, tokens)
    ranks = TwoRanks()
    stacks = [_stack(ranks), _stack(ranks)]
    log = []
    for layers in stacks:
        for layer in layers:
            _record(layer, "hc_pre", log, ranks, "mhc")
            _record(layer, "hc_fused_post_pre", log, ranks, "mhc")
            _record(layer.self_attn, "forward", log, ranks, "attn")
            _record(layer.mlp, "forward", log, ranks, "mlp")
    states = [gp.SpState("force", 2048, 2) for _ in range(2)]
    fwds = [gp.make_forward(stock_forward, _ops(ranks), st, _NoCuda) for st in states]
    got, _ = _run(ranks, fwds, tokens, passes=2, stacks=stacks)
    for r in range(2):
        assert torch.equal(got[r], ref[r])
        mine = [(tag, forced) for rank, tag, forced in log if rank == r]
        first, second = mine[:len(mine) // 2], mine[len(mine) // 2:]
        assert all(forced is None for _, forced in first)  # pass 1: stock, nothing forced
        # Pass 2 (SP): every mHC call at the full batch's token count, attention and MLP untouched.
        assert {(tag, forced) for tag, forced in second} == {("mhc", tokens), ("attn", None),
                                                            ("mlp", None)}
        assert sum(tag == "mhc" for tag, _ in second) == 2 * len(stacks[r])


def test_a_pass_that_would_not_be_exact_runs_stock():
    ref, _ = _run(TwoRanks(), stock_forward, 8)
    ranks = TwoRanks()
    states = [gp.SpState("force", 2048, 2) for _ in range(2)]
    ops = _ops(ranks, exact=lambda t, hidden, n: False)
    fwds = [gp.make_forward(stock_forward, ops, st, _NoCuda) for st in states]
    got, stacks = _run(ranks, fwds, 8, passes=2)
    for r in range(2):
        assert torch.equal(got[r], ref[r])
    n_layers = len(stacks[0])
    assert ranks.calls == {"all_reduce": 4 * n_layers, "all_gather": 0, "reduce_scatter": 0}
    assert all(s.ready and not s.pass_sp for s in states)


def test_measurement_skips_inexact_sizes_and_times_the_shard_at_the_full_split(monkeypatch):
    ranks = TwoRanks()
    layer = _layer_for_prepare()
    monkeypatch.setattr(gp, "T_GRID", (8, 16, 32))
    timed = []

    def fake_median(fn, torch_mod):
        timed.append(getattr(ranks.local, "forced", None))
        return 1.0

    monkeypatch.setattr(gp, "_median_ms", fake_median)
    ranks.local.rank = 0
    ops = _ops(ranks, exact=lambda t, hidden, n: t >= 16)
    ops.max_across_tp = lambda v: v
    state = gp.SpState("auto", 32, 2)
    gp.measure_t_star(layer, state, ops, _CpuTorch, "cpu")
    assert [row["tokens"] for row in state.table] == [16, 32]
    # Per row: mhc(T), mhc(T/2) inside full_split(T), all_reduce, all_gather, reduce_scatter.
    assert timed == [None, 16, None, None, None, None, 32, None, None, None]


# ------------------------------------------------------------------ KDA conv per slice


def _ref_conv(x, weight, bias, activation="silu", conv_states=None, has_initial_state=None,
              cache_indices=None, query_start_loc=None, metadata=None):
    """vLLM's causal_conv1d_fn contract on CPU: x (dim, T) channel-last, varlen, conv_states
    (cache, dim, width-1) updated in place, output allocated with empty_like(x)."""
    assert x.stride(0) == 1 and x.stride(1) > 1, "channel-last only, like the kernel's wrapper"
    out = torch.empty_like(x)
    width = weight.shape[1]
    for b in range(query_start_loc.numel() - 1):
        s, e = int(query_start_loc[b]), int(query_start_loc[b + 1])
        ci = int(cache_indices[b])
        hist = conv_states[ci].clone() if bool(has_initial_state[b]) else \
            torch.zeros(x.shape[0], width - 1, dtype=x.dtype)
        xs = torch.cat([hist, x[:, s:e]], dim=1)
        for t in range(e - s):
            acc = torch.zeros(x.shape[0], dtype=torch.float32)
            for k in range(width):
                acc = acc + weight[:, k].float() * xs[:, t + k].float()
            if bias is not None:
                acc = acc + bias.float()
            out[:, s + t] = torch.nn.functional.silu(acc).to(x.dtype)
        conv_states[ci].copy_(xs[:, -(width - 1):])
    return out


def _conv_inputs(p=8, width=4, lens=(5, 2, 9), seed=0):
    g = torch.Generator().manual_seed(seed)
    t = sum(lens)
    qkv = torch.randn(t, 3 * p, generator=g).to(torch.bfloat16)
    weight = torch.randn(3 * p, width, generator=g).to(torch.bfloat16)
    states = torch.randn(4, 3 * p, width - 1, generator=g).to(torch.bfloat16)
    qsl = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)
    has = torch.tensor([True, False, True][:len(lens)])
    idx = torch.tensor([2, 0, 3][:len(lens)], dtype=torch.int32)
    return qkv, weight, states, has, idx, qsl


def test_kda_conv_split_equals_the_merged_conv_and_is_dense():
    p = 8
    qkv, weight, states, has, idx, qsl = _conv_inputs(p=p, lens=(5, 2, 9))  # one sequence shorter than width
    s_stock, s_split = states.clone(), states.clone()
    merged = _ref_conv(qkv.transpose(0, 1), weight, None, conv_states=s_stock, has_initial_state=has,
                       cache_indices=idx, query_start_loc=qsl).transpose(0, 1)
    q0, k0, v0 = merged.split(p, dim=-1)
    q, k, v = gp.conv_split(_ref_conv, qkv, weight, None, s_split, has, idx, qsl, None, p)
    for a, b in ((q, q0), (k, k0), (v, v0)):
        assert torch.equal(a, b)
        assert a.is_contiguous()  # FlashKDA's .contiguous() is then a no-op
    assert not q0.is_contiguous()  # the stock split is row-strided: what FlashKDA copies
    assert torch.equal(s_split, s_stock)


def test_kda_conv_split_keeps_the_merged_call_with_a_bias():
    p = 8
    qkv, weight, states, has, idx, qsl = _conv_inputs(p=p)
    bias = torch.randn(3 * p).to(torch.bfloat16)
    calls = []

    def conv(x, *a, **kw):
        calls.append(tuple(x.shape))
        return _ref_conv(x, *a, **kw)

    q, k, v = gp.conv_split(conv, qkv, weight, bias, states, has, idx, qsl, None, p)
    assert calls == [(3 * p, qkv.shape[0])]
    assert not q.is_contiguous()


_KDA_SRC = '''
def eager_break_during_capture(fn):
    fn._decorated = True
    return fn


class Glm5NextLinearAttention:
    @eager_break_during_capture
    def _forward(self, qkv_ns, conv_weights, conv_bias, conv_state, has_initial_state,
                 non_spec_state_indices_tensor, non_spec_query_start_loc, attn_metadata_narrowed):
        if True:
%s
        return q_ns, k_ns, v_ns
'''


def _kda_module(tmp_path, body, name="kda_fake"):
    import importlib.util
    f = tmp_path / f"{name}.py"
    f.write_text(_KDA_SRC % body)
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.causal_conv1d_fn = _ref_conv
    return mod


def test_kda_recompiled_forward_takes_the_split_and_keeps_the_decorator(tmp_path):
    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    stock = mod.Glm5NextLinearAttention._forward
    new, why = gp.recompile_kda_forward(mod)
    assert new is not None, why
    assert getattr(new, "_decorated", False) and new._tessera_kda_conv_split
    assert "_tessera_glm53_conv_split" in new.__code__.co_names
    assert "_tessera_glm53_conv_split" not in vars(mod)  # vLLM's namespace untouched
    p = 8
    qkv, weight, states, has, idx, qsl = _conv_inputs(p=p)
    self_ = NS(local_projection_size=p)
    s1, s2 = states.clone(), states.clone()
    want = stock(self_, qkv, weight, None, s1, has, idx, qsl, None)
    got = new(self_, qkv, weight, None, s2, has, idx, qsl, None)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert all(t.is_contiguous() for t in got) and torch.equal(s1, s2)


@pytest.mark.parametrize("body, needle", [
    ("            q_ns = k_ns = v_ns = None", "occurs 0 times"),
    (gp.KDA_STOCK_CONV_BLOCK.rstrip("\n") + "\n" + gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"), "occurs 2 times"),
])
def test_kda_recompile_declines_unless_the_block_occurs_once(tmp_path, body, needle):
    new, why = gp.recompile_kda_forward(_kda_module(tmp_path, body))
    assert new is None and needle in why


def test_kda_recompile_declines_on_other_decorators(tmp_path):
    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    src = (tmp_path / "kda_fake.py").read_text().replace("    @eager_break_during_capture\n", "")
    (tmp_path / "kda_fake.py").write_text(src)
    new, why = gp.recompile_kda_forward(mod)
    assert new is None and "decorators" in why


def test_kda_recompile_compiles_exactly_the_edited_stock_method(tmp_path):
    """The served ``_forward`` is the stock method's own lines with the one block swapped,
    dedented and compiled under the override's file name, in a copy of the module's
    namespace.  This pins what runs, whichever module does the parse and the exec."""
    import ast
    import textwrap

    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    new, why = gp.recompile_kda_forward(mod)
    assert new is not None, why
    src = (tmp_path / "kda_fake.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == gp.KDA_CLASS)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == gp.KDA_METHOD)
    text = "".join(src.splitlines(keepends=True)[fn.lineno - 1:fn.end_lineno])
    text = textwrap.dedent(text.replace(gp.KDA_STOCK_CONV_BLOCK, gp.KDA_SPLIT_CONV_BLOCK))
    ns: dict = {}
    exec(compile(text, f"<tessera glm53_prefill: {gp.KDA_CLASS}.{gp.KDA_METHOD} conv split>", "exec"), ns)
    want, got = ns[gp.KDA_METHOD].__code__, new.__code__
    for attr in ("co_code", "co_consts", "co_names", "co_varnames", "co_filename", "co_firstlineno",
                 "co_argcount"):
        assert getattr(got, attr) == getattr(want, attr), attr
    assert set(new.__globals__) == set(vars(mod)) | {"_tessera_glm53_conv_split", gp.KDA_METHOD}
    assert new.__globals__["_tessera_glm53_conv_split"] is gp.conv_split


@pytest.fixture
def current_config(monkeypatch):
    import sys

    cfg = _config()
    vllm_config = NS(get_current_vllm_config_or_none=lambda: cfg)
    monkeypatch.setitem(sys.modules, "vllm", NS(config=vllm_config))
    return cfg


@pytest.mark.parametrize("value", ["1", "yes"])
def test_install_ignores_retired_onorm_flag(monkeypatch, current_config, value):
    monkeypatch.setenv("TESSERA_GLM53_ONORM_CUDA", value)
    gp.install_for_current_config()
    assert current_config.compilation_config.custom_ops == ["none"]
    for name in ("onorm_cuda_enabled", "enable_onorm_cuda", "ONORM_OP", "_ONORM_DONE"):
        assert not hasattr(gp, name), name


def test_serve_start_imports_and_install_order(monkeypatch, current_config):
    """SP and KDA check their module digests before the mHC fusion install."""
    import types

    from tessera.serving import mhc_fusion, stock_interface

    monkeypatch.setenv("TESSERA_GLM53_SP_MHC", "force")
    monkeypatch.setenv("TESSERA_GLM53_KDA_CONV_SPLIT", "on")
    monkeypatch.setattr(gp, "_INSTALLED", {})
    events = []

    def fake_import(name):
        events.append(("import", name))
        return types.ModuleType(name)  # no __file__, so no digest and no interface matches

    monkeypatch.setattr(stock_interface, "importlib", NS(import_module=fake_import))
    for module, fn_name in ((gp, "install_sp_mhc"), (gp, "install_kda_conv_split"),
                            (mhc_fusion, "install_mhc_fusion")):
        def wrapped(config, orig=getattr(module, fn_name), fn_name=fn_name):
            events.append(("install", fn_name))
            return orig(config)
        monkeypatch.setattr(module, fn_name, wrapped)

    gp.install_for_current_config()

    assert events == ([("install", "install_sp_mhc")]
                      + [("import", n) for n in gp.SP_MODULES]
                      + [("install", "install_kda_conv_split")]
                      + [("import", n) for n in gp.KDA_MODULES]
                      + [("install", "install_mhc_fusion")])


def test_kda_install_off_by_default_and_declines_on_digest_mismatch(monkeypatch, tmp_path):
    monkeypatch.delenv("TESSERA_GLM53_KDA_CONV_SPLIT", raising=False)
    assert gp.kda_conv_split_mode() == "off" and gp.install_kda_conv_split(_config()) is False
    monkeypatch.setenv("TESSERA_GLM53_KDA_CONV_SPLIT", "sometimes")
    with pytest.raises(ValueError):
        gp.kda_conv_split_mode()
    # The enabled installation is a separate process-configuration scenario.
    reset_for_tests("TESSERA_GLM53_KDA_CONV_SPLIT")
    monkeypatch.setenv("TESSERA_GLM53_KDA_CONV_SPLIT", "on")
    mod = _kda_module(tmp_path, gp.KDA_STOCK_CONV_BLOCK.rstrip("\n"))
    conv = NS(__name__=gp.KDA_MODULES[1], __file__=str(tmp_path / "kda_fake.py"))
    monkeypatch.setattr(gp, "_import_all", lambda names=gp.SP_MODULES: ((mod, conv), ""))
    stock = mod.Glm5NextLinearAttention._forward
    assert gp._install_kda_conv_split(_config()) is False  # digests are not the inspected ones
    assert mod.Glm5NextLinearAttention._forward is stock
    digest = hashlib.sha256((tmp_path / "kda_fake.py").read_bytes()).hexdigest()
    monkeypatch.setattr(gp, "_KDA_INTERFACES", (gp._Interface("test", (digest, digest)),))
    assert gp._install_kda_conv_split(_config()) is True
    assert mod.Glm5NextLinearAttention._forward._tessera_kda_conv_split
    assert gp._install_kda_conv_split(_config()) is True  # idempotent
    assert gp._install_kda_conv_split(_config(architectures=["Other"])) is False


def test_kda_pinned_interface_names_every_module():
    for interface in gp._KDA_INTERFACES:
        assert len(interface.digests) == len(gp.KDA_MODULES)
        assert all(len(d) == 64 for d in interface.digests)


@pytest.mark.parametrize("name, flag, mode", [
    ("install_sp_mhc", "TESSERA_GLM53_SP_MHC", "force"),
    ("install_kda_conv_split", "TESSERA_GLM53_KDA_CONV_SPLIT", "on"),
])
def test_install_decision_follows_config(monkeypatch, name, flag, mode):
    import weakref

    class Config(NS):
        pass

    calls = []

    def decide(config, *args):
        active = bool(config and config.active)
        calls.append(active)
        return active

    monkeypatch.setenv(flag, mode)
    monkeypatch.setattr(gp, "_INSTALLED", {})
    monkeypatch.setattr(gp, "id", lambda config: 1, raising=False)
    monkeypatch.setattr(gp, "_" + name, decide)
    install = getattr(gp, name)
    first = Config(active=True)
    ref = weakref.ref(first)
    assert install(first) and install(first)
    del first
    assert ref() is None
    second = NS(active=False)
    assert install(second) is False
    assert install(second) is False
    assert install(None) is False
    assert calls == [True, False, False]
