"""CPU token/stream fixtures; these do not qualify CUDA or NCCL arithmetic."""
from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from glm53_prefill_support import TwoRanks, _NoCuda, _ops, _run, stock_forward
from tessera.serving import glm53_prefill as gp
from tessera.serving.glm53_prefill import SplitForcer
from tessera.serving.sp_tile_overlap import (SiteOutputs, SpTileOverlap, SpTilePlan,
                                           make_pynccl_runner, pynccl_sp_decline, stock_post_pre_into)


def _ids(plan, rank):
    # Independent construction from global token positions, not plan.tiles/shard.
    ids = []
    for a in range(0, plan.tokens, plan.tile):
        length = min(plan.tile, plan.tokens - a)
        half = (length + 1) // 2
        ids.extend(range(a + rank * half, a + (rank + 1) * half))
    return ids


@pytest.mark.parametrize("tokens,tile", [(2048, 1024), (2049, 1024), (9, 4), (1, 2)])
@pytest.mark.parametrize("rank", [0, 1])
def test_initial_shard_owns_each_rank_half_of_every_tile(tokens, tile, rank):
    plan = SpTilePlan(tokens, tile)
    full = torch.arange(1, tokens + 1).reshape(tokens, 1)
    got = plan.shard(full, rank, torch).flatten().tolist()
    expected = [i + 1 if i < tokens else 0 for i in _ids(plan, rank)]
    assert got == expected


@pytest.mark.parametrize("args", [(0, 4), (9, 3), (9, 4, 4), (True, 4), (9, 2.0)])
def test_plan_refuses_unsupported_geometry(args):
    with pytest.raises(ValueError):
        SpTilePlan(*args)


class Stream:
    """Delayed tasks plus immutable event-record snapshots, like CUDA waits."""

    def __init__(self, name, log, *, ignore_waits=False):
        self.name, self.log, self.ignore_waits = name, log, ignore_waits
        self.tasks, self.cursor, self.synchronizations = [], 0, 0

    def enqueue(self, name, fn):
        self.log.append(("enqueue", self.name, name))
        self.tasks.append((name, fn))

    def wait_event(self, event):
        self.log.append(("wait", self.name, event.label))
        mark = event.mark
        assert mark is not None, "wait on an unrecorded event"
        if not self.ignore_waits:
            self.enqueue("wait:" + event.label, lambda: mark[0].flush(mark[1]))

    def flush(self, end=None):
        end = len(self.tasks) if end is None else end
        while self.cursor < end:
            name, fn = self.tasks[self.cursor]
            self.cursor += 1
            self.log.append(("execute", self.name, name))
            fn()

    def synchronize(self):
        self.synchronizations += 1
        self.flush()


class Event:
    def __init__(self, label, log):
        self.label, self.log, self.mark = label, log, None

    def record(self, stream):
        self.log.append(("record", stream.name, self.label))
        self.mark = (stream, len(stream.tasks))


def _storage(tensor):
    return tensor.untyped_storage().data_ptr()


def _runner(ranks=None, *, ignore_compute_waits=False, ignore_side_waits=False,
            capture=False, fail=None):
    log, kept, reduced_ready, mhc_ready = [], set(), set(), set()
    compute = Stream("compute", log, ignore_waits=ignore_compute_waits)
    side = Stream("side", log, ignore_waits=ignore_side_waits)
    count = {"rs": 0, "ag": 0, "events": 0}

    def event():
        count["events"] += 1
        return Event(str(count["events"]), log)

    def keep(tensor, stream):
        assert stream is side
        kept.add(_storage(tensor))
        log.append(("keep", _storage(tensor)))

    def rs(out, x, stream):
        assert _storage(out) in kept and _storage(x) in kept, "early owner release"
        i = count["rs"]
        count["rs"] += 1

        def action():
            value = ranks.sp_reduce_scatter(x) if ranks else x[:len(out)]
            out.copy_(value)
            reduced_ready.add(out.data_ptr())
        stream.enqueue("RS" + str(i), action)
        if fail == "rs" and i == 0:
            raise RuntimeError("partial RS enqueue")

    def ag(out, x, stream):
        assert _storage(out) in kept and _storage(x) in kept, "early owner release"
        i = count["ag"]
        count["ag"] += 1

        def action():
            if count["rs"]:
                assert x.data_ptr() in mhc_ready, "AG read before mHC"
            value = ranks.sp_all_gather(x) if ranks else torch.cat((x, x))
            out.copy_(value)
        stream.enqueue("AG" + str(i), action)
        if fail == "ag" and i == 0:
            raise RuntimeError("partial AG enqueue")

    def mhc(x, res, post, comb, out):
        def action():
            assert x.data_ptr() in reduced_ready, "mHC read before RS"
            _site(x, res, post, comb, out)
            mhc_ready.add(out.layer_input.data_ptr())
        compute.enqueue("MHC", action)
        if fail == "mhc":
            raise RuntimeError("partial mHC enqueue")

    split_calls = []
    @contextlib.contextmanager
    def full_split(tokens):
        split_calls.append(tokens)
        yield

    runner = SpTileOverlap(torch=torch, reduce_scatter_into=rs, all_gather_into=ag,
                           side=side, compute=lambda: compute, new_event=event, keep=keep,
                           full_split=full_split, capturing=lambda: capture)
    return NS(runner=runner, mhc=mhc, compute=compute, side=side, log=log,
              kept=kept, count=count, split_calls=split_calls)


def _site(x, res, post, comb, out):
    # Per-token fixture with explicit BF16 rounding and token-dependent state.
    # No stock mHC numerical or exact-reduction claim comes from this toy.
    out.residual.copy_((res.float() + x.float().unsqueeze(1) * post).to(torch.bfloat16))
    out.post.copy_(post + res[:, :, :1].float() / 128)
    out.comb.copy_(comb + post.transpose(1, 2) / 64)
    out.layer_input.copy_(out.residual.float().mean(1).to(torch.bfloat16))


def _inputs(tokens):
    gen = torch.Generator().manual_seed(tokens)
    parts = [torch.randn(tokens, 8, generator=gen).to(torch.bfloat16) for _ in range(2)]
    residual = torch.randn(tokens, 4, 8, generator=gen).to(torch.bfloat16)
    post = torch.randn(tokens, 4, 1, generator=gen)
    comb = torch.randn(tokens, 4, 4, generator=gen)
    return parts, residual, post, comb


def _expected(parts, residual, post, comb):
    out = SiteOutputs(torch.empty_like(residual), torch.empty_like(post),
                      torch.empty_like(comb), torch.empty_like(parts[0]))
    _site(parts[0] + parts[1], residual, post, comb, out)
    return out


@pytest.mark.parametrize("tokens,tile", [(8, 4), (9, 4), (17, 8), (1, 2)])
def test_two_ranks_reconstruct_global_order_and_preserve_all_site_outputs(tokens, tile):
    plan, ranks = SpTilePlan(tokens, tile), TwoRanks()
    parts, residual, post, comb = _inputs(tokens)
    expected = _expected(parts, residual, post, comb)

    def rank_run(rank):
        ranks.local.rank = rank
        ctx = _runner(ranks)
        initial = plan.shard(residual, rank, torch)
        local_post, local_comb = plan.shard(post, rank, torch), plan.shard(comb, rank, torch)
        initial_gather = ctx.runner.gather(plan, initial)
        ctx.compute.flush()
        assert torch.equal(initial_gather, residual)
        result = ctx.runner.run(plan, parts[rank], initial, local_post, local_comb, ctx.mhc)
        # Success has only enqueued waits; it never synchronizes the host.
        assert ctx.side.synchronizations == 0
        ctx.compute.flush()
        assert torch.equal(result.layer_input, expected.layer_input)
        for field in ("residual", "post", "comb"):
            # Exclude the padded dummy token, whose toy site inputs intentionally differ.
            ids = _ids(plan, rank)
            live = [j for j, i in enumerate(ids) if i < tokens]
            want = [i for i in ids if i < tokens]
            assert torch.equal(getattr(result, field)[live], getattr(expected, field)[want])
        assert ctx.split_calls == [tokens]
        return ctx

    with ThreadPoolExecutor(max_workers=2) as executor:
        contexts = list(executor.map(rank_run, range(2)))
    assert ranks.calls == {"all_reduce": 0, "all_gather": 2 * len(plan.tiles),
                           "reduce_scatter": len(plan.tiles)}
    for ctx in contexts:
        collectives = [item[2] for item in ctx.log
                       if item[0] == "enqueue" and item[1] == "side"
                       and item[2][:2] in ("RS", "AG")]
        # Initial gather, then one site's all RS before all AG.
        assert collectives[len(plan.tiles):] == (
            ["RS" + str(i) for i in range(len(plan.tiles))]
            + ["AG" + str(i + len(plan.tiles)) for i in range(len(plan.tiles))])


@pytest.mark.parametrize("mutation,needle", [("compute", "mHC read before RS"),
                                               ("side", "AG read before mHC")])
def test_missing_dependency_mutants_are_observed(mutation, needle):
    plan = SpTilePlan(9, 4)
    parts, residual, post, comb = _inputs(plan.tokens)
    ctx = _runner(ignore_compute_waits=mutation == "compute", ignore_side_waits=mutation == "side")
    ctx.runner.run(plan, parts[0], plan.shard(residual, 0, torch),
                   plan.shard(post, 0, torch), plan.shard(comb, 0, torch), ctx.mhc)
    # Execute the dependent stream first to expose the deliberately deleted wait.
    with pytest.raises(AssertionError, match=needle):
        (ctx.compute if mutation == "compute" else ctx.side).flush()


@pytest.mark.parametrize("fail", ["rs", "mhc", "ag"])
def test_partial_enqueue_or_consumer_failure_retires_side_work(fail):
    plan = SpTilePlan(9, 4)
    parts, residual, post, comb = _inputs(plan.tokens)
    ctx = _runner(fail=fail)
    with pytest.raises(RuntimeError, match="partial"):
        ctx.runner.run(plan, parts[0], plan.shard(residual, 0, torch),
                       plan.shard(post, 0, torch), plan.shard(comb, 0, torch), ctx.mhc)
    assert ctx.side.synchronizations == 1
    assert ctx.side.cursor == len(ctx.side.tasks)
    assert any(item == ("execute", "side", "RS0") for item in ctx.log)
    if fail == "ag":
        assert ("execute", "side", "AG0") in ctx.log
    # The non-reentrant guard is always released on failure.
    assert ctx.runner._lock.acquire(blocking=False)
    ctx.runner._lock.release()


def test_owner_registration_precedes_collectives_and_deleted_registration_is_observed(monkeypatch):
    plan = SpTilePlan(9, 4)
    parts, residual, post, comb = _inputs(plan.tokens)
    ctx = _runner()
    monkeypatch.setattr(ctx.runner, "keep", lambda tensor, stream: None)
    with pytest.raises(AssertionError, match="early owner release"):
        ctx.runner.run(plan, parts[0], plan.shard(residual, 0, torch),
                       plan.shard(post, 0, torch), plan.shard(comb, 0, torch), ctx.mhc)
    assert ctx.count["rs"] == 0


def test_capture_refuses_before_allocations_or_collectives():
    ctx = _runner(capture=True)
    with pytest.raises(RuntimeError, match="graph capture"):
        ctx.runner.gather(SpTilePlan(8, 4), torch.ones(4, 8))
    assert ctx.log == []


def test_overlapping_calls_refuse_before_collectives():
    ctx = _runner()
    ctx.runner._lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="already in flight"):
            ctx.runner.gather(SpTilePlan(8, 4), torch.ones(4, 8))
    finally:
        ctx.runner._lock.release()
    assert ctx.log == []


@pytest.mark.parametrize("bad", ["shape", "dtype", "stride"])
def test_invalid_site_inputs_refuse_before_any_enqueue(bad):
    plan = SpTilePlan(9, 4)
    parts, residual, post, comb = _inputs(plan.tokens)
    x = parts[0]
    local_res, local_post, local_comb = [plan.shard(t, 0, torch) for t in (residual, post, comb)]
    if bad == "shape":
        local_res = local_res[:-1]
    elif bad == "dtype":
        x = x.float()
    else:
        x = torch.zeros(9, 16, dtype=torch.bfloat16)[:, ::2]
    ctx = _runner()
    with pytest.raises(ValueError):
        ctx.runner.run(plan, x, local_res, local_post, local_comb, ctx.mhc)
    assert ctx.log == []


def test_stock_adapter_uses_explicit_kernels_and_full_batch_split_for_one_row_tail():
    split = SplitForcer(lambda block_k, k, grid: grid)
    calls = []
    def post(comb, res, post, x, out, hc, hidden):
        calls.append(("post", len(x)))
        out.copy_(res)
    def gemm(res, fn, **kwargs):
        calls.append(("gemm", len(res), split(64, res.shape[1], (len(res) + 63) // 64)))
        return torch.zeros(1, len(res), 24), torch.zeros(1, len(res))
    def pre(mul, sqr, scale, base, res, post, comb, x, *args, **kwargs):
        calls.append(("pre", len(res)))
        post.zero_(); comb.zero_(); x.zero_()
    k = NS(torch=torch, post=post, gemm=gemm, pre=pre)
    adapter = stock_post_pre_into(k, fn=torch.zeros(24, 32), scale=torch.zeros(3),
                                  base=torch.zeros(24), rms_eps=1e-5, hc_pre_eps=1e-6,
                                  hc_sinkhorn_eps=1e-6, hc_post_mult_value=2, sinkhorn_repeat=20)
    with split.full_batch(2049):
        for tokens in (512, 1):
            res = torch.ones(tokens, 4, 8, dtype=torch.bfloat16)
            out = SiteOutputs(torch.empty_like(res), torch.empty(tokens, 4, 1),
                              torch.empty(tokens, 4, 4), torch.empty(tokens, 8, dtype=torch.bfloat16))
            adapter(out.layer_input, res, out.post, out.comb, out)
    assert calls == [("post", 512), ("gemm", 512, 33), ("pre", 512),
                     ("post", 1), ("gemm", 1, 33), ("pre", 1)]


@pytest.mark.parametrize("case", ["ok", "custom", "missing_custom", "symm", "unknown_symm",
                                  "rocm", "missing_nccl", "disabled", "tp4", "missing_method",
                                  "unavailable", "missing_available", "suspended", "missing_suspended"])
def test_sp_route_matches_pinned_pynccl_branch_or_declines(case):
    nccl = NS(world_size=2, available=True, disabled=False, _suspended=False,
              reduce_scatter=lambda *a: None, all_gather=lambda *a: None)
    dc = NS(world_size=2, ca_comm=None, pynccl_comm=nccl)
    symm, rocm = False, False
    if case == "custom": dc.ca_comm = object()
    if case == "missing_custom": del dc.ca_comm
    if case == "symm": symm = True
    if case == "unknown_symm": symm = None
    if case == "rocm": rocm = True
    if case == "missing_nccl": del dc.pynccl_comm
    if case == "disabled": nccl.disabled = True
    if case == "unavailable": nccl.available = False
    if case == "missing_available": del nccl.available
    if case == "suspended": nccl._suspended = True
    if case == "missing_suspended": del nccl._suspended
    if case == "tp4": nccl.world_size = 4
    if case == "missing_method": del nccl.all_gather
    assert (pynccl_sp_decline(dc, symmetric_ag_rs=symm, rocm=rocm) is None) == (case == "ok")


@pytest.mark.parametrize("extra", [["--tokens", "8192"], ["--tile", "512"],
                                    ["--iterations", "65"], ["--pairs", "3"],
                                    ["--tokens", "2048", "2048"],
                                    ["--timeout-seconds", "181"]])
def test_gpu_probe_refuses_protocol_expansion(extra):
    from experiments.mhc.sp_tile_probe import parse_args
    base = ["--rank", "0", "--init-method", "tcp://127.0.0.1:39951",
            "--model", "/model", "--out", "/output"]
    with pytest.raises(SystemExit) as exc:
        parse_args(base + extra)
    assert exc.value.code == 2


def test_gpu_probe_retains_explicit_pair_and_finite_work():
    from experiments.mhc.sp_tile_probe import parse_args
    args = parse_args(["--rank", "1", "--init-method", "tcp://10.0.0.1:39951",
                       "--model", "/model", "--out", "/output"])
    assert (args.rank, args.tokens, args.tile, args.iterations, args.pairs) == (
        1, [512, 2048, 2049], 1024, 32, 2)


def test_pynccl_binding_keeps_reduce_op_default_and_passes_stream_by_name():
    side, compute, calls = object(), object(), []
    def rs(out, x, op="SUM", stream=None):
        calls.append(("rs", out, x, op, stream))
    def ag(out, x, stream=None):
        calls.append(("ag", out, x, stream))
    cuda = NS(Stream=lambda: side, current_stream=lambda: compute, Event=lambda: None,
              is_current_stream_capturing=lambda: False)
    runner = make_pynccl_runner(NS(cuda=cuda), NS(reduce_scatter=rs, all_gather=ag), lambda t: None)
    runner.reduce_scatter_into("out", "in", side)
    runner.all_gather_into("out", "in", side)
    assert calls == [("rs", "out", "in", "SUM", side), ("ag", "out", "in", side)]


def test_unreadable_route_facts_decline():
    class Unreadable:
        @property
        def world_size(self):
            raise OSError("unreadable")
    assert pynccl_sp_decline(Unreadable(), symmetric_ag_rs=False) == "no TP2 device communicator"


# Pinned no-op writer reproduction and CPU SP collective safety controls.

@pytest.mark.parametrize("disabled_rank", [0, 1])
def test_disabled_stock_noop_writer_is_declined_before_any_rank_shards(disabled_rank):
    ranks = TwoRanks()
    forwarded, writer_calls, availability = [], [0, 0], [0, 0]
    for rank in range(2):
        ops = _ops(ranks)
        def available(_rank=rank):
            availability[_rank] += 1
            # Both ranks decide before changing their activation shape.
            return not ranks.max_across_tp(float(_rank == disabled_rank))
        def rs(x, _rank=rank):
            writer_calls[_rank] += 1
            # The pinned PyNccl method returns without writing when disabled.
            # Poison makes its containing CudaCommunicator's torch.empty output
            # deterministic in this CPU reproduction, rather than lucky memory.
            if _rank == disabled_rank:
                # Still exchange input so the stand-in peer's control can finish.
                ranks.sp_reduce_scatter(x)
                return torch.full_like(x[:len(x)//2], float("nan"))
            return ranks.sp_reduce_scatter(x)
        ops.sp_available, ops.sp_reduce_scatter = available, rs
        forwarded.append(gp.make_forward(stock_forward, ops, gp.SpState("force", 8, 2), _NoCuda))
    with pytest.raises(RuntimeError, match="SP collective unavailable before activation"):
        _run(ranks, forwarded, 8, passes=2)
    assert writer_calls == [0, 0]
    assert availability == [1, 1]


def _dc():
    nccl = NS(available=True, disabled=False, _suspended=False, world_size=2,
              reduce_scatter=lambda *a: None, all_gather=lambda *a: None)
    return NS(world_size=2, ca_comm=None, pynccl_comm=nccl)


@pytest.mark.parametrize("fault", ["none", "disabled", "unavailable", "suspended", "custom",
                                   "symm", "missing", "unknown", "world", "method"])
def test_only_an_active_inspected_sp_writer_is_available(fault):
    dc = _dc()
    symm = False
    if fault == "disabled": dc.pynccl_comm.disabled = True
    if fault == "unavailable": dc.pynccl_comm.available = False
    if fault == "suspended": dc.pynccl_comm._suspended = True
    if fault == "custom": dc.ca_comm = object()
    if fault == "symm": symm = True
    if fault == "missing": dc.pynccl_comm = None
    if fault == "unknown": del dc.pynccl_comm.disabled
    if fault == "world": dc.pynccl_comm.world_size = 1
    if fault == "method": del dc.pynccl_comm.reduce_scatter
    why = gp.sp_collective_decline(dc, symmetric_ag_rs=symm)
    assert (why is None) == (fault == "none")


def _guard(dc, *, capturing=False, agree=None):
    return gp.SpCollectiveGuard(route=lambda: gp.sp_collective_decline(dc, symmetric_ag_rs=False),
                               agree=agree or (lambda value: value),
                               capturing=lambda: capturing, owner=lambda: dc.pynccl_comm)


def test_disabled_writer_cannot_reach_stock_noop_and_resume_restores_availability():
    dc = _dc()
    guard = _guard(dc)
    assert guard.available()
    called = []
    dc.pynccl_comm.disabled = True
    assert not guard.available()
    with pytest.raises(RuntimeError, match="SP collective unavailable"):
        guard.call(lambda x: called.append(x), "input")
    assert called == []
    dc.pynccl_comm.disabled = False
    assert guard.available()
    assert guard.call(lambda x: x, "input") == "input"


def test_suspend_is_unavailable_even_with_disabled_false_and_resume_restores_it():
    dc = _dc()
    guard = _guard(dc)
    dc.pynccl_comm._suspended = True
    assert not guard.available()
    dc.pynccl_comm._suspended = False
    assert guard.available()


def test_capture_makes_no_control_collective_or_sp_writer_call():
    calls = []
    guard = _guard(_dc(), capturing=True, agree=lambda value: calls.append(value))
    assert not guard.available()
    with pytest.raises(RuntimeError, match="capture"):
        guard.call(lambda x: calls.append(x), "input")
    assert calls == []


def test_peer_transient_disable_refuses_both_ranks_before_either_writer():
    ranks = TwoRanks()
    written = []
    dcs = [_dc(), _dc()]
    dcs[1].pynccl_comm.disabled = True
    def worker(rank):
        ranks.local.rank = rank
        guard = _guard(dcs[rank], agree=ranks.max_across_tp)
        assert not guard.available()  # one agreement at activation, before any writer
        with pytest.raises(RuntimeError, match="SP collective unavailable"):
            guard.call(lambda x: written.append(rank), "input")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, range(2)))
    assert written == []


def test_active_writer_arguments_results_and_operation_order_are_unchanged():
    calls = []
    agreements = []
    guard = _guard(_dc(), agree=lambda value: (agreements.append(value), value)[1])
    assert guard.available()
    for name in ("AG", "RS", "AG"):
        assert guard.call(lambda x, _name=name: (calls.append((_name, x)), x)[1], name) == name
    assert calls == [("AG", "AG"), ("RS", "RS"), ("AG", "AG")]
    assert agreements == [0.0]  # no CPU control exchange at individual RS/AG boundaries


def test_unqualified_midpass_owner_replacement_refuses_before_enqueue_without_exchange():
    dc, agreements, written = _dc(), [], []
    guard = _guard(dc, agree=lambda value: (agreements.append(value), value)[1])
    assert guard.available()
    dc.pynccl_comm = NS(**dc.pynccl_comm.__dict__)
    with pytest.raises(RuntimeError, match="SP collective unavailable"):
        guard.call(lambda x: written.append(x), "input")
    assert agreements == [0.0] and written == []


@pytest.mark.parametrize("case", ["profile", "small", "below", "declined", "capture"])
def test_non_sp_pass_preserves_stock_fallback_without_querying_writer(case):
    reference_ranks, ranks = TwoRanks(), TwoRanks()
    passes = 1 if case == "profile" else 2
    reference, _ = _run(reference_ranks, stock_forward, 8, passes=passes)
    forwards = []
    for rank in range(2):
        state = gp.SpState("force", 8, 2)
        if case == "below": state.t_star = 1024
        if case == "declined": state.declined = "unsupported layer"
        ops = _ops(ranks, exact=lambda *a: case != "small")
        ops.sp_available = lambda: pytest.fail("non-SP pass queried unavailable writer")
        forwards.append(gp.make_forward(stock_forward, ops, state,
            NS(cuda=NS(is_current_stream_capturing=lambda: case == "capture"))))
    result, _ = _run(ranks, forwards, 8, passes=passes)
    assert all(torch.equal(a, b) for a, b in zip(reference, result))
    assert ranks.calls == {"all_reduce": 6 * passes, "all_gather": 0, "reduce_scatter": 0}


def test_auto_measurement_skips_unsupported_writer_then_preserves_profile_fallback():
    ranks = TwoRanks()
    checked = [0, 0]
    forwards = []
    for rank in range(2):
        ops = _ops(ranks)
        def available(_rank=rank):
            checked[_rank] += 1
            return False
        ops.sp_available = available
        forwards.append(gp.make_forward(stock_forward, ops, gp.SpState("auto", 8, 2), _NoCuda))
    outputs, _ = _run(ranks, forwards, 8)
    assert checked == [1, 1]
    assert all(torch.isfinite(x).all() for x in outputs)
    assert ranks.calls == {"all_reduce": 6, "all_gather": 0, "reduce_scatter": 0}


@pytest.mark.parametrize("disabled,has_suspend", [(False, True), (False, False), (True, True)])
def test_pinned_suspend_resume_preserve_disabled_and_change_only_supported_suspension(disabled, has_suspend):
    # Exact method slices from the pinned image, attributed by full module SHA.
    # Executed only inside the admitted CPU test, with NCCL calls as stand-ins.
    fixture = json.loads((Path(__file__).parent / "fixtures/pynccl_lifecycle_20260929.json").read_text())
    assert fixture["source_sha256"] == gp._INTERFACES[0].digests[gp.SP_MODULES.index(
        "vllm.distributed.device_communicators.pynccl")]
    calls, flag = [], object()
    namespace = {"logger": NS(warning_once=lambda *a: calls.append("warning")),
                 "_NCCL_SUSPEND_MEM": flag}
    for method in fixture["methods"].values():
        exec(compile(method["source"], "<pinned PyNccl lifecycle CPU fixture>", "exec"), namespace)
    obj = NS(disabled=disabled, _suspended=False, comm=object(), nccl=NS(
        has_symbol=lambda name: has_suspend,
        ncclCommSuspend=lambda comm, flags: calls.append(("suspend", comm, flags)),
        ncclCommResume=lambda comm: calls.append(("resume", comm))))
    namespace["suspend"](obj)
    assert obj.disabled is disabled
    assert obj._suspended == (not disabled and has_suspend)
    namespace["resume"](obj)
    assert obj.disabled is disabled and obj._suspended is False
    expected = [] if disabled else [("suspend", obj.comm, flag), ("resume", obj.comm)] if has_suspend else ["warning"]
    assert calls == expected
